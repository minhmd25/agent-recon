"""ReconOrchestrator — the phase-driven state machine (plan §8).

Ties every layer together:

  Phase 0  Boot            : scope, browser up, init-script injected
  Phase 1  Passive recon   : goto base, collectors on, robots, common paths, regex JS
  Phase 2  Aggressive crawl: SPA-nav BFS, dom_extract, normalize/dedup, submit forms
  Phase 3  Selective agent : gating -> form-fill / auth / js-extract / classify
  Phase 4  Report          : export JSON + Markdown

Phases 1–2 are pure deterministic (0 token) and usable with --no-llm. The LLM is
only ever touched in Phase 3 (and on-demand form fills during Phase 2 via the hook).
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from urllib.parse import urljoin

from .agent.auth_classifier import classify_auth
from .agent.classifier import ClassificationStats, apply_rule_categories, classify_endpoints
from .agent.client import LLMClient
from .agent.form_filler import fill_form
from .agent.gating import classify_side_effect
from .agent.js_extractor import llm_extract_endpoints, regex_extract_endpoints
from .browser.auth import perform_login
from .browser.engine import PlaywrightEngine
from .browser.spa_nav import QUEUE_LOG_NAME, SpaNavigator
from .config import ReconConfig
from .handoff.target_profile import build_target_profile
from .logsetup import get_logger
from .report.exporter import write_reports
from .safety.guards import is_logout
from .safety.rate_limit import RateLimiter
from .safety.scope import ScopeGuard
from .store.endpoint_store import EndpointStore
from .store.facets import enrich_store
from .store.models import (
    SIDE_EFFECT_IDEMPOTENT,
    ActionLog,
)

# Common config/doc paths worth probing directly (plan §6, Phase 1).
COMMON_PATHS = [
    "/robots.txt",
    "/sitemap.xml",
    "/swagger.json",
    "/openapi.json",
    "/api/swagger.json",
    "/api/docs",
    "/api/openapi.json",
    "/.well-known/openid-configuration",
    "/graphql",
]

log = get_logger(__name__)

MAX_FORM_FILL_FIELDS = 12
DESTRUCTIVE_FORM_HINTS = (
    "delete",
    "deleteall",
    "remove",
    "destroy",
    "drop",
    "wipe",
    "deactivate",
    "inactive",
    "reset",
    "xóa",
    "xoa",
    "hủy",
    "huy",
)


class ReconOrchestrator:
    def __init__(self, config: ReconConfig):
        self.config = config.finalize().prepare_output_dir()
        self.store = EndpointStore(
            max_distinct_per_segment=self.config.budget.max_distinct_per_segment
        )
        self.scope = ScopeGuard(self.config.scope)
        self.rate = RateLimiter(self.config.safety.rate_limit_rps)
        self.llm = LLMClient(self.config.llm, self.config.budget)
        self.engine = PlaywrightEngine(self.config, self.store, self.scope)
        self.authenticated = False
        self._current_phase = "init"
        self._finished = False
        self._attempted_forms: set[str] = set()
        self._crawl_meta: dict = {}
        self._llm_meta: dict = {}
        # Where login landed us (e.g. a dashboard) — seeded into the crawl so the
        # authenticated area is explored, not just the public entry point.
        self._post_login_url: str | None = None
        # Host-level facts for the OWASP-checklist handoff (built in Phase 1).
        self._target_profile: dict = {}

    async def run(self) -> dict:
        self._ensure_queue_log_file()
        log.info("recon start: target=%s mode=%s", self.config.target_url,
                 "safe" if self.config.safety.safe_mode else "aggressive")
        try:
            self._current_phase = "phase 0 boot"
            await self._phase0_boot()
            if self._stop_at(0):
                return await self._finish(status="stopped")

            self._current_phase = "phase 1 passive"
            await self._phase1_passive()
            if self._stop_at(1):
                return await self._finish(status="stopped")

            self._current_phase = "phase 2 crawl"
            await self._phase2_crawl()
            if self._stop_at(2):
                return await self._finish(status="stopped")

            self._current_phase = "phase 3 agent"
            await self._phase3_agent()
            return await self._finish(status="completed")
        except BaseException as exc:
            status = "interrupted" if _is_interruption(exc) else "failed"
            _clear_current_task_cancellation(exc)
            if status == "interrupted":
                log.warning("recon interrupted during %s; writing partial report",
                            self._current_phase, exc_info=exc)
            else:
                log.exception("recon failed during %s; writing partial report",
                              self._current_phase)
            await self._finish_after_failure(status, exc)
            raise

    # --- Phase 0 -------------------------------------------------------------

    async def _phase0_boot(self) -> None:
        log.info("phase 0: boot — launching browser (headless=%s)", self.config.headless)
        await self.engine.start()
        # Authenticate before anything else so the whole crawl is logged-in.
        if self.config.auth.enabled:
            log.info("phase 0: authenticating as %s", self.config.auth.username)
            try:
                self.authenticated = await perform_login(
                    self.engine, self.config.auth, self.llm
                )
                if self.authenticated:
                    # Remember the landing page so Phase 2 explores it too.
                    landing = self.engine.page.url
                    if self.scope.in_scope(landing):
                        self._post_login_url = landing
            except Exception:
                log.exception("phase 0: login error — continuing unauthenticated")
                self.authenticated = False
            self.store.log_action(
                ActionLog(
                    kind="navigate",
                    target="login",
                    detail=f"user={self.config.auth.username}",
                    performed=self.authenticated,
                    reason="" if self.authenticated else "login not confirmed",
                )
            )

    # --- Phase 1: passive ----------------------------------------------------

    async def _phase1_passive(self) -> None:
        log.info("phase 1: passive recon at %s", self.config.target_url)
        await self.engine.goto(self.config.target_url)

        # robots (only enforced if respect_robots; always fetched for record)
        robots = await self.engine.fetch_text(
            urljoin(self.config.target_url, "/robots.txt")
        )
        if robots:
            self.scope.set_robots(robots)

        # Host-level profile for the handoff (serves the host-level WSTG items
        # without touching the endpoint list). Best-effort; never breaks the run.
        try:
            self._target_profile = await build_target_profile(
                self.engine, self.config, robots_present=bool(robots)
            )
        except Exception:
            log.exception("phase 1: target profile build failed (continuing)")

        # probe common doc/config paths
        found_paths = 0
        for path in COMMON_PATHS:
            url = urljoin(self.config.target_url, path)
            if not self.scope.in_scope(url):
                continue
            text = await self.engine.fetch_text(url)
            if text:
                self.store.add_api("GET", url, resource_type="document", source="network")
                found_paths += 1
        log.info("phase 1: probed %d common paths (%d responded)",
                 len(COMMON_PATHS), found_paths)

        # regex-extract endpoints from inline + linked JS bundles
        await self._scan_js_bundles()
        log.info("phase 1 done: %d api endpoints so far", len(self.store.api_endpoints))

    async def _scan_js_bundles(self) -> None:
        try:
            scripts = await self.engine.page.evaluate(
                "() => Array.from(document.scripts).map(s => s.src).filter(Boolean)"
            )
        except Exception:
            scripts = []
        # inline scripts
        try:
            inline = await self.engine.page.evaluate(
                "() => Array.from(document.scripts).filter(s=>!s.src)"
                ".map(s=>s.textContent).join('\\n')"
            )
        except Exception:
            inline = ""

        bundle_texts: list[str] = [inline] if inline else []
        for src in scripts[:20]:
            if not self.scope.in_scope(src):
                continue
            text = await self.engine.fetch_text(src)
            if text:
                bundle_texts.append(text)
        log.debug("phase 1: scanning %d JS bundle(s) for endpoints", len(bundle_texts))

        for text in bundle_texts:
            for ep in regex_extract_endpoints(text):
                full = urljoin(self.config.target_url, ep)
                if self.scope.in_scope(full):
                    self.store.add_api("GET", full, source="js_bundle")
            # hard/minified bundles -> LLM (Phase-3-style, but cheap & local here)
            if self.llm.enabled and not self.llm.budget_exceeded() and len(text) > 2000:
                for ep in await llm_extract_endpoints(text[:8000], self.llm):
                    full = urljoin(self.config.target_url, ep)
                    if self.scope.in_scope(full):
                        self.store.add_api("GET", full, source="js_bundle")

    # --- Phase 2: aggressive crawl ------------------------------------------

    async def _phase2_crawl(self) -> None:
        log.info("phase 2: crawl (max_pages=%d, max_depth=%d)",
                 self.config.budget.max_pages, self.config.budget.max_depth)
        navigator = SpaNavigator(
            self.engine, self.store, self.config, self.rate, on_form=self._handle_form
        )
        seeds = [self._post_login_url] if self._post_login_url else None
        if seeds:
            log.info("phase 2: seeding crawl with post-login page %s", seeds[0])
        await navigator.crawl(self.config.target_url, seeds=seeds)
        self._crawl_meta = navigator.summary()
        log.info("phase 2 done: %d api endpoints, %d routes, %d forms (stop=%s, queued=%d)",
                 len(self.store.api_endpoints), len(self.store.routes),
                 len(self.store.forms), self._crawl_meta.get("crawl_stop_reason"),
                 self._crawl_meta.get("queue_remaining", 0))

    async def _handle_form(self, form) -> None:
        """Phase-3 hook fired during crawl: decide + (maybe) submit a form."""
        form_key = self._form_attempt_key(form)
        if form_key in self._attempted_forms:
            log.debug("form skipped (already attempted): %s", form.action)
            return
        self._attempted_forms.add(form_key)

        form.side_effect = classify_side_effect(form)

        # safe-mode: record forms by default; submit only explicitly-allowed GET/search forms.
        if self.config.safety.safe_mode and not self.config.safety.safe_submit_get_forms:
            form.skip_reason = "safe-mode: form submission disabled"
            return
        if self.config.safety.safe_mode and form.side_effect != SIDE_EFFECT_IDEMPOTENT:
            form.skip_reason = "safe-mode: mutating form not submitted"
            return
        if not self.config.safety.submit_mutating_forms and (
            form.side_effect != SIDE_EFFECT_IDEMPOTENT
        ):
            form.skip_reason = "submit_mutating_forms disabled"
            return

        # never submit a logout form
        joined = " ".join(
            str(f.get("name", "")) + " " + str(f.get("id", "")) for f in form.fields
        )
        if is_logout(joined) or is_logout(form.action):
            form.skip_reason = "logout form (guarded)"
            log.debug("form skipped (logout guard): %s", form.action)
            return

        # When authenticated, don't re-submit the login form — it would churn the
        # session and add noise. We already have a valid session from Phase 0.
        if self.authenticated and self._is_login_form(form):
            form.skip_reason = "login form (already authenticated)"
            log.debug("form skipped (already authenticated): %s", form.action)
            return

        if self._is_destructive_form(form):
            form.skip_reason = "destructive form guarded"
            log.debug("form skipped (destructive guard): %s", form.action)
            return

        fillable_count = self._fillable_field_count(form)
        if fillable_count > MAX_FORM_FILL_FIELDS:
            form.skip_reason = f"large form skipped ({fillable_count} fillable fields)"
            log.debug("form skipped (too many fields): %s", form.action)
            return

        # fill (heuristic + LLM if gating says so)
        values = await fill_form(form, self.llm, self.config.llm.form_field_threshold)
        if not values:
            form.skip_reason = "no fillable fields"
            log.debug("form skipped (no fillable fields): %s", form.action)
            return
        log.info("form submit: %s %s (%d fields, filled_by=%s)",
                 form.method.upper(), form.action, len(values), form.filled_by)
        await self._submit_form(form, values)

    @staticmethod
    def _form_attempt_key(form) -> str:
        """Dedupe equivalent form submissions across route aliases.

        Global SPA widgets such as the navbar search box appear on every route
        with the current page URL as their action. If we include the action, the
        crawler submits the same widget repeatedly. GET forms are read/filter
        flows, so their field signature is the useful crawl unit; for mutating
        multi-field forms, keep the full form key.
        """
        if str(form.method).lower() == "get" and len(form.fields) <= 1:
            return f"get {ReconOrchestrator._form_action_template(form.action)}"
        if len(form.fields) <= 1 or str(form.method).lower() == "get":
            names = ReconOrchestrator._form_field_signature(form)
            return f"{form.method.lower()} fields [{names}]"
        return form.key()

    @staticmethod
    def _form_action_template(action: str) -> str:
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        parts = urlsplit(action or "")
        query = urlencode([(k, "") for k, _ in parse_qsl(parts.query, keep_blank_values=True)])
        return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), query, ""))

    @staticmethod
    def _form_field_signature(form) -> str:
        names = [
            str(
                f.get("name")
                or f.get("id")
                or f.get("selector")
                or f.get("placeholder")
                or f.get("label")
                or ""
            )
            for f in form.fields
            if ReconOrchestrator._is_fillable_field(f)
        ]
        if not names:
            names = [
                str(
                    f.get("name")
                    or f.get("id")
                    or f.get("selector")
                    or f.get("placeholder")
                    or f.get("label")
                    or ""
                )
                for f in form.fields
            ]
        return ",".join(sorted(n for n in names if n))

    @staticmethod
    def _fillable_field_count(form) -> int:
        return sum(1 for f in form.fields if ReconOrchestrator._is_fillable_field(f))

    @staticmethod
    def _is_destructive_form(form) -> bool:
        haystack = " ".join(
            [
                str(form.action or ""),
                str(form.method or ""),
                str(form.ui_selector or ""),
                str(form.submit_selector or ""),
                " ".join(
                    str(
                        f.get("name")
                        or f.get("id")
                        or f.get("placeholder")
                        or f.get("label")
                        or f.get("selector")
                        or ""
                    )
                    for f in form.fields
                ),
            ]
        ).lower()
        return any(hint in haystack for hint in DESTRUCTIVE_FORM_HINTS)

    @staticmethod
    def _is_login_form(form) -> bool:
        """A form containing a password field is treated as a login form."""
        return any(
            str(f.get("type", "")).lower() == "password" for f in form.fields
        )

    async def _submit_form(self, form, values: dict) -> None:
        page = self.engine.page
        await self.rate.acquire()
        try:
            for field in form.fields:
                key = self._field_key(field)
                if not key or key not in values or not self._is_fillable_field(field):
                    continue
                await self._fill_field(page, form, field, values[key])
            # submit
            submit_sel = self._submit_selector(form)
            btn = await page.query_selector(submit_sel)
            if btn:
                await btn.click(timeout=3000)
            else:
                await page.keyboard.press("Enter")
            await self.engine.wait_settled()
            form.submitted = True
            self.store.log_action(
                ActionLog(kind="submit", target=form.key(), detail=form.action)
            )
        except Exception as exc:
            form.skip_reason = f"submit error: {type(exc).__name__}"
            self.store.log_action(
                ActionLog(kind="submit", target=form.key(), detail=form.action,
                          performed=False, reason=form.skip_reason)
            )

    @staticmethod
    def _field_key(field: dict) -> str:
        return str(
            field.get("name")
            or field.get("id")
            or field.get("selector")
            or field.get("placeholder")
            or field.get("label")
            or ""
        )

    @staticmethod
    def _is_fillable_field(field: dict) -> bool:
        ftype = str(field.get("type", "")).lower()
        return ftype not in {"hidden", "submit", "button", "reset", "image", "file"} and (
            not bool(field.get("disabled"))
        )

    async def _fill_field(self, page, form, field: dict, value: object) -> None:
        el = None
        for selector in self._field_selectors(form, field):
            try:
                el = await page.query_selector(selector)
            except Exception:
                el = None
            if el:
                break
        if not el:
            return

        ftype = str(field.get("type", "")).lower()
        tag = str(field.get("tag", "")).lower()
        role = str(field.get("role", "")).lower()
        text = str(value)
        try:
            if tag == "mat-select" or role == "combobox":
                await el.click(timeout=3000)
                await page.wait_for_timeout(150)
                option = await page.query_selector(
                    "mat-option:not([disabled]), [role=\"option\"]:not([aria-disabled=\"true\"])"
                )
                if option:
                    await option.click(timeout=3000)
            elif ftype == "checkbox":
                if text.lower() in {"", "0", "false", "no", "off"}:
                    await el.uncheck()
                else:
                    await el.check()
            elif ftype == "radio":
                await el.check()
            elif tag == "select":
                await el.select_option(text)
            else:
                await el.fill(text)
        except Exception:
            log.debug("could not fill field %s on %s", self._field_key(field), form.action)

    @staticmethod
    def _field_selectors(form, field: dict) -> list[str]:
        selectors: list[str] = []
        if field.get("selector"):
            selectors.append(str(field["selector"]))
        prefix = f"{form.ui_selector} " if form.ui_selector else ""
        name = field.get("name")
        field_id = field.get("id")
        if name:
            selectors.append(f"{prefix}[name={_css_string(str(name))}]")
        if field_id:
            selectors.append(f"{prefix}[id={_css_string(str(field_id))}]")
        return selectors

    @staticmethod
    def _submit_selector(form) -> str:
        if getattr(form, "submit_selector", ""):
            return form.submit_selector
        if form.ui_selector:
            return (
                f"{form.ui_selector} button[type=\"submit\"], "
                f"{form.ui_selector} input[type=\"submit\"], "
                f"{form.ui_selector} [role=\"button\"]"
            )
        return 'button[type="submit"], input[type="submit"], [role="button"]'

    # --- Phase 3: selective agent -------------------------------------------

    async def _phase3_agent(self) -> None:
        if not self.llm.enabled:
            log.info("phase 3: skipped (LLM disabled)")
            return
        log.info("phase 3: LLM enrichment (%s)", self.config.llm.model)
        # auth classification on the base page text
        try:
            text = await self.engine.page.evaluate(
                "() => document.body ? document.body.innerText.slice(0, 500) : ''"
            )
            if text:
                auth = await classify_auth(text, self.llm)
                self.store.log_action(
                    ActionLog(kind="navigate", target="auth-classify",
                              detail=str(auth.get("type")))
                )
        except Exception:
            pass

        # Cheap rules first; the LLM only handles the ambiguous tail.
        endpoints = self.store.api_endpoints
        stats = ClassificationStats()
        stats.rule_categorized = apply_rule_categories(endpoints)
        ambiguous = [ep for ep in endpoints if not ep.category]
        max_ambiguous = max(0, self.config.llm.max_classify_endpoints)
        if max_ambiguous:
            ambiguous = ambiguous[:max_ambiguous]

        applied = stats.rule_categorized
        if ambiguous and not self.llm.budget_exceeded():
            mapping = await classify_endpoints(ambiguous, self.llm, stats)
            for ep in endpoints:
                if ep.category:
                    continue
                if ep.key() in mapping:
                    ep.category = mapping[ep.key()]
                    applied += 1

        categorized = sum(1 for ep in endpoints if ep.category)
        self._llm_meta = {
            "rule_categorized": stats.rule_categorized,
            "llm_attempted": stats.llm_attempted,
            "llm_mapped": stats.llm_mapped,
            "llm_failures": stats.llm_failures,
            "categorized": categorized,
            "total_endpoints": len(endpoints),
        }
        log.info(
            "phase 3 done: categorized %d/%d endpoints (rules=%d, llm=%d/%d, failures=%d, %d LLM calls, %d tokens)",
            categorized, len(endpoints), stats.rule_categorized, stats.llm_mapped,
            stats.llm_attempted, stats.llm_failures, self.llm.calls, self.llm.tokens_used,
        )

    # --- finish / report -----------------------------------------------------

    def _ensure_queue_log_file(self) -> None:
        """Create the live queue artifact before Phase 2 has anything to write."""
        path = os.path.join(self.config.output_dir, QUEUE_LOG_NAME)
        if os.path.exists(path):
            return
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "event": "created",
            "phase": self._current_phase,
            "queue_size": 0,
            "seen_count": 0,
            "pages_visited": 0,
            "pending_preview": [],
            "detail": "crawl queue will be populated when phase 2 starts",
        }
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _stop_at(self, phase: int) -> bool:
        return self.config.stop_after_phase is not None and self.config.stop_after_phase <= phase

    async def _finish(self, *, status: str = "completed",
                      error: BaseException | None = None) -> dict:
        await self.engine.stop()
        # Deterministic enrichment runs ALWAYS (even --no-llm / early stop) so the
        # report + handoff always carry rule categories and facets — this is what
        # fixes the "category=null / no facets" gap that forced re-reads downstream.
        self._enrich_store()
        meta = self._build_meta(status=status, error=error)
        export = self.store.export()
        json_path, md_path = write_reports(self.store, self.config, meta, self.config.output_dir)
        self._write_handoff_artifacts(export)
        self._finished = True
        log.info("%s report written: %s",
                 "partial" if status != "completed" else "final", md_path)
        return {
            "export": export,
            "meta": meta,
            "json_path": json_path,
            "md_path": md_path,
            "log_path": meta["log_path"],
        }

    def _enrich_store(self) -> None:
        """Apply deterministic categories + handoff facets to the live store."""
        try:
            apply_rule_categories(self.store.api_endpoints)
            # When the run authenticated, the logged-in surface answers 200 where
            # it would 401/403 anonymously — pass that so auth_required is inferred
            # for the protected surface (otherwise IDOR/authz checks get nothing).
            enrich_store(self.store, authenticated=self.authenticated)
        except Exception:
            log.exception("enrichment failed (continuing)")

    def _write_handoff_artifacts(self, export: dict) -> None:
        """Write target_profile.json / catalog.json / workplan.json (KE_HOACH §B).

        Best-effort: a failure here never breaks the canonical report.
        """
        try:
            from .handoff.catalog import ReconCatalog, build_catalog
            from .handoff.planner import build_workplan, load_rules

            out = self.config.output_dir
            self._dump_json(os.path.join(out, "target_profile.json"), self._target_profile)

            catalog_dict = build_catalog(export, self._target_profile)
            self._dump_json(os.path.join(out, "catalog.json"), catalog_dict)

            workplan = build_workplan(ReconCatalog(catalog_dict), load_rules())
            self._dump_json(os.path.join(out, "workplan.json"), workplan)

            log.info("handoff: catalog.json (%d endpoints, %d forms), workplan.json (%d WSTG items)",
                     catalog_dict["counts"]["endpoints"], catalog_dict["counts"]["forms"],
                     len(workplan))
        except Exception:
            log.exception("handoff artifact write failed (continuing)")

    @staticmethod
    def _dump_json(path: str, data: object) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

    async def _finish_after_failure(self, status: str, error: BaseException) -> None:
        if self._finished:
            return
        try:
            result = await self._finish(status=status, error=error)
            log.error("partial artifacts written: %s  %s  %s",
                      result["json_path"], result["md_path"], result["log_path"])
        except BaseException:
            log.exception("could not write partial report")
            await self.engine.stop()

    def _build_meta(self, *, status: str = "completed",
                    error: BaseException | None = None) -> dict:
        partial = status != "completed"
        meta = {
            "target": self.config.target_url,
            "scope_hosts": self.config.scope.hosts,
            "mode": "safe" if self.config.safety.safe_mode else "aggressive",
            "run_status": status,
            "completed": status == "completed",
            "partial": partial,
            "current_phase": self._current_phase,
            "output_dir": self.config.output_dir,
            "authenticated": self.authenticated,
            "auth_user": self.config.auth.username if self.authenticated else None,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "llm_enabled": self.llm.enabled,
            "llm_calls": self.llm.calls,
            "llm_tokens": self.llm.tokens_used,
            "log_path": os.path.join(self.config.output_dir, "recon.log"),
            "queue_log_path": os.path.join(self.config.output_dir, QUEUE_LOG_NAME),
        }
        meta.update(self._crawl_meta)
        meta.update({f"llm_{k}": v for k, v in self._llm_meta.items()})
        if self._crawl_meta:
            meta["coverage_complete"] = self._crawl_meta.get("crawl_stop_reason") == "queue_empty"
        if error is not None:
            meta["error_type"] = type(error).__name__
            meta["error"] = str(error)
        return meta


def _is_interruption(exc: BaseException) -> bool:
    return isinstance(exc, KeyboardInterrupt | asyncio.CancelledError)


def _clear_current_task_cancellation(exc: BaseException) -> None:
    if not isinstance(exc, asyncio.CancelledError):
        return
    task = asyncio.current_task()
    if task is None or not hasattr(task, "uncancel"):
        return
    while task.cancelling():
        task.uncancel()


def _css_string(value: str) -> str:
    import json

    return json.dumps(value)
