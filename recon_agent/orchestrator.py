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

import os
from datetime import UTC
from urllib.parse import urljoin

from .agent.auth_classifier import classify_auth
from .agent.classifier import classify_endpoints
from .agent.client import LLMClient
from .agent.form_filler import fill_form
from .agent.gating import classify_side_effect
from .agent.js_extractor import llm_extract_endpoints, regex_extract_endpoints
from .browser.auth import perform_login
from .browser.engine import PlaywrightEngine
from .browser.spa_nav import SpaNavigator
from .config import ReconConfig
from .logsetup import get_logger
from .report.exporter import write_reports
from .safety.guards import is_logout
from .safety.rate_limit import RateLimiter
from .safety.scope import ScopeGuard
from .store.endpoint_store import EndpointStore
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


class ReconOrchestrator:
    def __init__(self, config: ReconConfig):
        self.config = config.finalize()
        self.store = EndpointStore(
            max_distinct_per_segment=self.config.budget.max_distinct_per_segment
        )
        self.scope = ScopeGuard(self.config.scope)
        self.rate = RateLimiter(self.config.safety.rate_limit_rps)
        self.llm = LLMClient(self.config.llm, self.config.budget)
        self.engine = PlaywrightEngine(self.config, self.store, self.scope)
        self.authenticated = False
        # Where login landed us (e.g. a dashboard) — seeded into the crawl so the
        # authenticated area is explored, not just the public entry point.
        self._post_login_url: str | None = None

    async def run(self) -> dict:
        log.info("recon start: target=%s mode=%s", self.config.target_url,
                 "safe" if self.config.safety.safe_mode else "aggressive")
        await self._phase0_boot()
        if self._stop_at(0):
            return await self._finish()

        await self._phase1_passive()
        if self._stop_at(1):
            return await self._finish()

        await self._phase2_crawl()
        if self._stop_at(2):
            return await self._finish()

        await self._phase3_agent()
        return await self._finish()

    # --- Phase 0 -------------------------------------------------------------

    async def _phase0_boot(self) -> None:
        log.info("phase 0: boot — launching browser (headless=%s)", self.config.headless)
        await self.engine.start()
        # Authenticate before anything else so the whole crawl is logged-in.
        if self.config.auth.enabled:
            log.info("phase 0: authenticating as %s", self.config.auth.username)
            try:
                self.authenticated = await perform_login(self.engine, self.config.auth)
                if self.authenticated:
                    # Remember the landing page so Phase 2 explores it too.
                    landing = self.engine.page.url
                    if self.scope.in_scope(landing):
                        self._post_login_url = landing
            except Exception as exc:
                log.error("phase 0: login error (%s) — continuing unauthenticated",
                          type(exc).__name__)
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
        log.info("phase 2 done: %d api endpoints, %d routes, %d forms",
                 len(self.store.api_endpoints), len(self.store.routes),
                 len(self.store.forms))

    async def _handle_form(self, form) -> None:
        """Phase-3 hook fired during crawl: decide + (maybe) submit a form."""
        form.side_effect = classify_side_effect(form)

        # safe-mode: only submit idempotent forms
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

        # fill (heuristic + LLM if gating says so)
        values = await fill_form(form, self.llm, self.config.llm.form_field_threshold)
        log.info("form submit: %s %s (%d fields, filled_by=%s)",
                 form.method.upper(), form.action, len(values), form.filled_by)
        await self._submit_form(form, values)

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
            # locate the form by selector if available, else by index
            for name, value in values.items():
                sel = f'{form.ui_selector} [name="{name}"]' if form.ui_selector else f'[name="{name}"]'
                try:
                    el = await page.query_selector(sel)
                    if el:
                        await el.fill(str(value))
                except Exception:
                    continue
            # submit
            submit_sel = (
                f'{form.ui_selector} [type="submit"]'
                if form.ui_selector
                else '[type="submit"]'
            )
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

        # classify all collected endpoints, write categories back
        if not self.llm.budget_exceeded():
            mapping = await classify_endpoints(self.store.api_endpoints, self.llm)
            applied = 0
            for ep in self.store.api_endpoints:
                if ep.key() in mapping:
                    ep.category = mapping[ep.key()]
                    applied += 1
            log.info("phase 3 done: categorized %d/%d endpoints (%d LLM calls, %d tokens)",
                     applied, len(self.store.api_endpoints), self.llm.calls,
                     self.llm.tokens_used)

    # --- finish / report -----------------------------------------------------

    def _stop_at(self, phase: int) -> bool:
        return self.config.stop_after_phase is not None and self.config.stop_after_phase <= phase

    async def _finish(self) -> dict:
        await self.engine.stop()
        meta = self._build_meta()
        export = self.store.export()
        out_dir = self.config.output_dir
        if self.config.output_per_run:
            from datetime import datetime
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(out_dir, stamp)
        json_path, md_path = write_reports(self.store, self.config, meta, out_dir)
        log.info("report written: %s", md_path)
        return {
            "export": export,
            "meta": meta,
            "json_path": json_path,
            "md_path": md_path,
        }

    def _build_meta(self) -> dict:
        from datetime import datetime

        return {
            "target": self.config.target_url,
            "scope_hosts": self.config.scope.hosts,
            "mode": "safe" if self.config.safety.safe_mode else "aggressive",
            "authenticated": self.authenticated,
            "auth_user": self.config.auth.username if self.authenticated else None,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "llm_enabled": self.llm.enabled,
            "llm_calls": self.llm.calls,
            "llm_tokens": self.llm.tokens_used,
        }
