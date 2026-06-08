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

from datetime import UTC
from urllib.parse import urljoin

from .agent.auth_classifier import classify_auth
from .agent.classifier import classify_endpoints
from .agent.client import LLMClient
from .agent.form_filler import fill_form
from .agent.gating import classify_side_effect
from .agent.js_extractor import llm_extract_endpoints, regex_extract_endpoints
from .browser.engine import PlaywrightEngine
from .browser.spa_nav import SpaNavigator
from .config import ReconConfig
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

    async def run(self) -> dict:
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
        await self.engine.start()

    # --- Phase 1: passive ----------------------------------------------------

    async def _phase1_passive(self) -> None:
        await self.engine.goto(self.config.target_url)

        # robots (only enforced if respect_robots; always fetched for record)
        robots = await self.engine.fetch_text(
            urljoin(self.config.target_url, "/robots.txt")
        )
        if robots:
            self.scope.set_robots(robots)

        # probe common doc/config paths
        for path in COMMON_PATHS:
            url = urljoin(self.config.target_url, path)
            if not self.scope.in_scope(url):
                continue
            text = await self.engine.fetch_text(url)
            if text:
                self.store.add_api("GET", url, resource_type="document", source="network")

        # regex-extract endpoints from inline + linked JS bundles
        await self._scan_js_bundles()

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
        navigator = SpaNavigator(
            self.engine, self.store, self.config, self.rate, on_form=self._handle_form
        )
        await navigator.crawl(self.config.target_url)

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
            return

        # fill (heuristic + LLM if gating says so)
        values = await fill_form(form, self.llm, self.config.llm.form_field_threshold)
        await self._submit_form(form, values)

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
            return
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
            for ep in self.store.api_endpoints:
                if ep.key() in mapping:
                    ep.category = mapping[ep.key()]

    # --- finish / report -----------------------------------------------------

    def _stop_at(self, phase: int) -> bool:
        return self.config.stop_after_phase is not None and self.config.stop_after_phase <= phase

    async def _finish(self) -> dict:
        await self.engine.stop()
        meta = self._build_meta()
        export = self.store.export()
        json_path, md_path = write_reports(self.store, self.config, meta, self.config.output_dir)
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
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "llm_enabled": self.llm.enabled,
            "llm_calls": self.llm.calls,
            "llm_tokens": self.llm.tokens_used,
        }
