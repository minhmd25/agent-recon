"""ReconOrchestrator — the phase-driven state machine (plan §8).

Ties every layer together:

  Phase 0  Boot            : scope, browser up, init-script injected
  Phase 1  Passive recon   : base page, collectors, configured documents, JS evidence
  Phase 2  Active crawl    : novelty queue, DOM extraction, normalize/dedup, forms
  Phase 3  Selective agent : gating -> form-fill / auth / js-extract / classify
  Phase 4  Report          : export JSON + Markdown

Phases 1–2 are pure deterministic (0 token) and usable with --no-llm. The LLM is
only ever touched in Phase 3 (and on-demand form fills during Phase 2 via the hook).
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from hashlib import sha256
from urllib.parse import urljoin, urlsplit

from .agent.auth_classifier import classify_auth
from .agent.classifier import enrich_endpoints
from .agent.client import LLMClient
from .agent.form_filler import (
    field_is_fillable,
    field_key,
    fill_form,
    form_value_signature,
    refine_form_values,
)
from .agent.gating import classify_side_effect
from .agent.js_extractor import (
    has_unresolved_request_construction,
    llm_extract_endpoints,
    regex_extract_absolute_urls,
    regex_extract_endpoints,
    regex_extract_requests,
)
from .browser.auth import perform_login
from .browser.doc_extract import (
    extract_oidc_endpoints,
    extract_openapi_endpoints,
    extract_sitemap,
    looks_like_graphql,
)
from .browser.engine import PlaywrightEngine
from .browser.spa_nav import SpaNavigator
from .browser.url_families import sample_url_families
from .config import ReconConfig
from .logsetup import get_logger
from .report.exporter import write_reports
from .safety.guards import InteractionPolicy
from .safety.rate_limit import RateLimiter
from .safety.scope import ScopeGuard
from .store.endpoint_store import EndpointStore
from .store.models import (
    SIDE_EFFECT_IDEMPOTENT,
    ActionLog,
)
from .store.normalize import is_static_asset

log = get_logger(__name__)

_MAX_SCRIPT_URLS = 100
_MAX_BUNDLE_CHARS = 1_000_000
_MAX_LLM_JS_CHARS = 8_000
_MAX_SITEMAP_FILES = 20
_MAX_SITEMAP_URLS = 500

def _sample_sitemap_seeds(
    urls: list[str], *, total_limit: int, per_template: int, threshold: int
) -> list[str]:
    return sample_url_families(
        urls,
        total_limit=total_limit,
        per_family=per_template,
        threshold=threshold,
    )


class ReconOrchestrator:
    def __init__(self, config: ReconConfig):
        self.config = config.finalize()
        self.store = EndpointStore(
            max_distinct_per_segment=self.config.budget.max_distinct_per_segment,
            ignored_crawl_query_params=(
                self.config.policy.ignored_crawl_query_params
            ),
            navigation_query_params=self.config.policy.navigation_query_params,
        )
        self.scope = ScopeGuard(self.config.scope)
        self.rate = RateLimiter(self.config.effective_rate_limit_rps)
        self.llm = LLMClient(self.config.llm, self.config.budget)
        self.engine = PlaywrightEngine(self.config, self.store, self.scope)
        self._interaction_policy = InteractionPolicy.from_config(
            self.config.safety, self.config.policy
        )
        self.authenticated = False
        self._scanned_script_urls: set[str] = set()
        self._scanned_inline_hashes: set[str] = set()
        self._handled_form_submissions: set[str] = set()
        self._form_value_cache: dict[tuple, dict[str, str]] = {}
        self._llm_js_calls = 0
        self._llm_js_started_monotonic: float | None = None
        self._llm_enriched_endpoints = 0
        self._base_visible_text = ""
        self._base_auth_surface = False
        self._auth_classification: dict | None = None
        self._discovered_seeds: list[str] = []
        # Where login landed us (e.g. a dashboard) — seeded into the crawl so the
        # authenticated area is explored, not just the public entry point.
        self._post_login_url: str | None = None
        self._pages_visited = 0
        self._family_targets_skipped = 0
        self._interaction_time_budget_hits = 0
        self._low_yield_page_stops = 0
        self._crawl_stop_reason = "not started"
        self._state_graph_export: dict = {
            "stats": {
                "node_count": 0,
                "visited_node_count": 0,
                "edge_count": 0,
                "state_signature_count": 0,
            },
            "nodes": [],
            "edges": [],
        }
        self._run_started_at: datetime | None = None
        self._run_started_monotonic: float | None = None

    async def run(self) -> dict:
        self._run_started_at = datetime.now(timezone.utc)
        self._run_started_monotonic = time.monotonic()
        log.info("recon start: target=%s mode=%s", self.config.target_url,
                 "safe" if self.config.safety.safe_mode else "aggressive")
        try:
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
        except asyncio.CancelledError:
            # SIGINT cancels the asyncio main task. Preserve the useful partial
            # inventory and make interruption a normal, auditable stop instead
            # of discarding a long-running scan with a traceback.
            self._crawl_stop_reason = "interrupted by operator; partial report"
            log.warning("recon interrupted; writing partial report")
            return await self._finish()
        except BaseException:
            # A failed phase must not strand Chromium/context processes. _finish()
            # already closes on success; stop() is idempotent for error paths.
            await self.engine.stop()
            raise

    # --- Phase 0 -------------------------------------------------------------

    async def _phase0_boot(self) -> None:
        log.info("phase 0: boot — launching browser (headless=%s)", self.config.headless)
        await self.engine.start()
        await self._load_robots_rules()
        # Authenticate before anything else so the whole crawl is logged-in.
        if self.config.auth.enabled:
            log.info("phase 0: authenticating as %s", self.config.auth.username)
            try:
                login_url = self.config.auth.login_url or self.config.target_url
                if not self.scope.allowed_by_robots(login_url):
                    log.warning("phase 0: login blocked by robots.txt: %s", login_url)
                    self.authenticated = False
                else:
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
        if self.config.safety.require_auth and not self.authenticated:
            raise RuntimeError("authentication is required but login was not confirmed")

    async def _load_robots_rules(self) -> None:
        """Load robots policy for every explicitly configured target origin."""
        if not self.config.scope.respect_robots:
            return

        target = urlsplit(self.config.target_url)
        origins: list[str] = [f"{target.scheme}://{target.netloc}"]
        if self.config.auth.login_url:
            login = urlsplit(self.config.auth.login_url)
            if login.scheme and login.netloc:
                origins.append(f"{login.scheme}://{login.netloc}")
        for host in self.config.scope.hosts:
            value = str(host).strip()
            if not value:
                continue
            parsed = urlsplit(value if "://" in value else f"{target.scheme}://{value}")
            if parsed.scheme and parsed.netloc:
                origins.append(f"{parsed.scheme}://{parsed.netloc}")

        for origin in dict.fromkeys(origins):
            robots_url = urljoin(origin + "/", "robots.txt")
            robots = await self.engine.fetch_text(robots_url)
            self.scope.set_robots(robots or "", origin=origin)
            log.debug("robots loaded for %s (%s)", origin, "found" if robots else "empty")

    # --- Phase 1: passive ----------------------------------------------------

    async def _phase1_passive(self) -> None:
        log.info("phase 1: passive recon at %s", self.config.target_url)
        if not self.scope.allowed_by_robots(self.config.target_url):
            log.warning("phase 1: target blocked by robots.txt: %s", self.config.target_url)
            return
        await self.engine.goto(self.config.target_url)
        try:
            base_snapshot = await self.engine.page.evaluate(
                """() => ({
                  text: document.body ? document.body.innerText.slice(0, 500) : '',
                  authSurface: Boolean(document.querySelector(
                    "input[type='password'], input[autocomplete='current-password'], " +
                    "input[autocomplete='one-time-code']"
                  ))
                })"""
            )
            if isinstance(base_snapshot, dict):
                self._base_visible_text = str(base_snapshot.get("text") or "")
                self._base_auth_surface = bool(base_snapshot.get("authSurface"))
        except Exception:
            self._base_visible_text = ""
            self._base_auth_surface = False

        # Probe common discovery documents, but only record responses whose
        # content validates. Many SPAs return their index HTML with 200 for every
        # unknown path; treating those as Swagger/GraphQL creates false positives.
        found_paths = 0
        probe_paths = list(dict.fromkeys(self.config.policy.passive_probe_paths))
        for path in probe_paths:
            url = urljoin(self.config.target_url, path)
            if not self.scope.in_scope(url):
                continue
            text = await self.engine.fetch_text(url)
            if text and await self._consume_discovery_document(url, text):
                found_paths += 1
        log.info("phase 1: probed %d configured paths (%d validated)",
                 len(probe_paths), found_paths)

        # regex-extract endpoints from inline + linked JS bundles
        await self._scan_js_bundles()
        log.info("phase 1 done: %d api endpoints so far", len(self.store.api_endpoints))

    async def _consume_discovery_document(self, url: str, text: str) -> bool:
        """Classify a probed discovery document by validated content."""
        endpoints = extract_openapi_endpoints(text, url)
        if endpoints:
            self.store.add_api("GET", url, resource_type="document", source="network")
            for endpoint in endpoints:
                if self.scope.in_scope(endpoint.url):
                    self.store.add_api(
                        endpoint.method,
                        endpoint.url,
                        resource_type="spec",
                        source="api_spec",
                        param_names=endpoint.param_names,
                    )
            return True

        if await self._consume_sitemap(url, text):
            return True

        endpoints = extract_oidc_endpoints(text)
        if endpoints:
            self.store.add_api("GET", url, resource_type="document", source="network")
            for endpoint in endpoints:
                if self.scope.in_scope(endpoint.url):
                    self.store.add_api(
                        endpoint.method, endpoint.url, resource_type="spec", source="api_spec"
                    )
            return True

        if looks_like_graphql(text):
            self.store.add_api("POST", url, resource_type="graphql", source="api_spec")
            return True
        return False

    async def _consume_sitemap(self, url: str, text: str, depth: int = 0) -> bool:
        kind, locations = extract_sitemap(text)
        if not kind:
            return False
        self.store.add_api("GET", url, resource_type="document", source="network")
        if kind == "sitemapindex" and depth < 2:
            for nested_url in locations[:_MAX_SITEMAP_FILES]:
                if not self.scope.in_scope(nested_url):
                    continue
                nested = await self.engine.fetch_text(nested_url)
                if nested:
                    await self._consume_sitemap(nested_url, nested, depth + 1)
            return True

        for location in locations:
            if len(self._discovered_seeds) >= _MAX_SITEMAP_URLS:
                break
            if self.scope.in_scope(location) and self.scope.allowed_by_robots(location):
                self._discovered_seeds.append(location)
        return True

    async def _scan_js_bundles(self) -> None:
        scan_started = time.monotonic()
        scan_limit = self.config.budget.max_js_scan_seconds

        def remaining_scan_seconds() -> float | None:
            if scan_limit <= 0:
                return None
            return max(0.0, scan_limit - (time.monotonic() - scan_started))

        def document_identity(value: str) -> tuple[str, str, str]:
            parts = urlsplit(urljoin(self.config.target_url, value))
            path = parts.path.rstrip("/") or "/"
            return parts.scheme.lower(), parts.netloc.lower(), path

        known_navigation_identities = {
            document_identity(value)
            for value in (
                self.config.target_url,
                *self._discovered_seeds,
                *(
                    [self._post_login_url]
                    if self._post_login_url
                    else []
                ),
                *(
                    node.get("url", "")
                    for node in self._state_graph_export.get("nodes", [])
                    if node.get("url")
                ),
                *(route.path for route in self.store.routes),
            )
        }

        def is_known_navigation(value: str) -> bool:
            return document_identity(value) in known_navigation_identities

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

        bundle_texts: list[str] = []
        if inline:
            digest = sha256(inline.encode("utf-8", errors="ignore")).hexdigest()
            if digest not in self._scanned_inline_hashes:
                self._scanned_inline_hashes.add(digest)
                bundle_texts.append(inline[:_MAX_BUNDLE_CHARS])

        # The context collector also sees lazy/dynamic chunks loaded after the
        # initial document. Preserve discovery order while removing duplicates.
        observed_scripts = list(dict.fromkeys([*scripts, *self.engine.collector.script_urls]))
        new_script_count = 0
        for src in observed_scripts:
            remaining = remaining_scan_seconds()
            if remaining is not None and remaining <= 0:
                log.warning("JS scan time budget exhausted (%gs)", scan_limit)
                break
            if src in self._scanned_script_urls:
                continue
            if not self.scope.in_scope(src):
                continue
            if new_script_count >= _MAX_SCRIPT_URLS:
                break
            new_script_count += 1
            # An unreachable script should not consume the same budget again on
            # every pass; this marks attempted URLs, while the per-pass counter
            # still allows newly-observed lazy chunks through.
            self._scanned_script_urls.add(src)
            fetch_limit = self.config.budget.max_js_fetch_seconds
            timeout = fetch_limit if fetch_limit > 0 else None
            if remaining is not None:
                timeout = min(timeout, remaining) if timeout is not None else remaining
            try:
                if timeout is None:
                    text = await self.engine.fetch_text(src)
                else:
                    text = await asyncio.wait_for(
                        self.engine.fetch_text(src), timeout=timeout
                    )
            except TimeoutError:
                log.debug("JS bundle fetch timed out after %gs: %s", timeout, src)
                continue
            if text:
                bundle_texts.append(text[:_MAX_BUNDLE_CHARS])
        log.debug("phase 1: scanning %d JS bundle(s) for endpoints", len(bundle_texts))

        def learned_endpoint_namespaces() -> set[str]:
            learned: set[str] = set()
            for endpoint in self.store.api_endpoints:
                if endpoint.resource_type == "document":
                    continue
                examples = endpoint.raw_examples or [endpoint.url_template]
                if all(is_static_asset(example) for example in examples):
                    continue
                for example in examples:
                    segments = [
                        part for part in urlsplit(example).path.split("/") if part
                    ]
                    if segments:
                        learned.add("/" + segments[0])
            return learned

        # Pass 1 trusts fetch/XHR evidence plus method calls inside namespaces
        # already observed in runtime traffic.
        inferred_paths: set[str] = set()
        runtime_namespaces = learned_endpoint_namespaces()
        for text in bundle_texts:
            for method, ep in regex_extract_requests(
                text, learned_namespaces=runtime_namespaces
            ):
                full = urljoin(self.config.target_url, ep)
                if self.scope.in_scope(full) and not is_known_navigation(full):
                    self.store.add_api(method, full, source="js_bundle")
                    inferred_paths.add(ep)

        # Fetch/XHR calls can establish additional namespaces. Re-run method
        # calls with that expanded evidence before considering loose literals.
        learned_namespaces = learned_endpoint_namespaces()
        for text in bundle_texts:
            for method, ep in regex_extract_requests(
                text, learned_namespaces=learned_namespaces
            ):
                full = urljoin(self.config.target_url, ep)
                if self.scope.in_scope(full) and not is_known_navigation(full):
                    self.store.add_api(method, full, source="js_bundle")
                    inferred_paths.add(ep)

        for text in bundle_texts:
            for ep in regex_extract_endpoints(
                text, learned_namespaces=learned_namespaces
            ):
                if ep in inferred_paths:
                    continue
                full = urljoin(self.config.target_url, ep)
                if self.scope.in_scope(full) and not is_known_navigation(full):
                    self.store.add_api("GET", full, source="js_bundle")
            # Absolute literals remain candidates but do not bootstrap a path
            # namespace because they lack request-call evidence.
            for endpoint_url in regex_extract_absolute_urls(text):
                if endpoint_url in inferred_paths:
                    continue
                if (
                    self.scope.in_scope(endpoint_url)
                    and not is_known_navigation(endpoint_url)
                ):
                    self.store.add_api("GET", endpoint_url, source="js_bundle")
            # LLM is reserved for request expressions the deterministic parser
            # can prove are unresolved. A shared call/wall budget spans both the
            # initial and lazy-bundle passes.
            if self._llm_js_started_monotonic is None:
                self._llm_js_started_monotonic = time.monotonic()
            llm_js_seconds = self.config.llm.max_js_enrichment_seconds
            within_llm_js_time = (
                llm_js_seconds <= 0
                or time.monotonic() - self._llm_js_started_monotonic < llm_js_seconds
            )
            if (
                self.llm.enabled
                and not self.llm.budget_exceeded()
                and self._llm_js_calls < self.config.llm.max_js_enrichment_calls
                and within_llm_js_time
                and has_unresolved_request_construction(text)
            ):
                self._llm_js_calls += 1
                for ep in await llm_extract_endpoints(text[:_MAX_LLM_JS_CHARS], self.llm):
                    full = urljoin(self.config.target_url, ep)
                    if self.scope.in_scope(full) and not is_known_navigation(full):
                        self.store.add_api("GET", full, source="js_bundle")

    # --- Phase 2: aggressive crawl ------------------------------------------

    async def _phase2_crawl(self) -> None:
        log.info("phase 2: crawl (max_pages=%d, max_depth=%d)",
                 self.config.budget.max_pages, self.config.budget.max_depth)
        navigator = SpaNavigator(
            self.engine, self.store, self.config, self.rate, on_form=self._handle_form
        )
        seeds = _sample_sitemap_seeds(
            self._discovered_seeds,
            total_limit=self.config.budget.max_sitemap_urls,
            per_template=self.config.budget.max_sitemap_urls_per_template,
            threshold=self.config.budget.max_distinct_per_segment,
        )
        if self._post_login_url:
            seeds.insert(0, self._post_login_url)
        seeds = list(dict.fromkeys(seeds)) or None
        if self._post_login_url:
            log.info("phase 2: seeding crawl with post-login page %s", self._post_login_url)
        if self._discovered_seeds:
            selected_seed_count = len(seeds or []) - (1 if self._post_login_url else 0)
            log.info(
                "phase 2: selected %d/%d sitemap URL(s) across URL families",
                max(0, selected_seed_count),
                len(self._discovered_seeds),
            )
        try:
            await navigator.crawl(self.config.target_url, seeds=seeds)
        finally:
            # Also preserve live progress when SIGINT cancels the crawl.
            self._pages_visited = navigator.pages_visited
            self._family_targets_skipped = navigator.family_targets_skipped
            self._interaction_time_budget_hits = navigator.interaction_time_budget_hits
            self._low_yield_page_stops = navigator.low_yield_page_stops
            state_graph = getattr(navigator, "state_graph", None)
            if state_graph is not None:
                self._state_graph_export = state_graph.export()
                for node in self._state_graph_export.get("nodes", []):
                    if node.get("url"):
                        self.store.mark_navigation_url(str(node["url"]))
            if navigator.stop_reason:
                self._crawl_stop_reason = navigator.stop_reason
        # A second pass picks up lazy chunks observed while routes/buttons/forms
        # were exercised. Already-scanned scripts are skipped, so this stays cheap.
        await self._scan_js_bundles()
        log.info("phase 2 done: %d api endpoints, %d routes, %d forms",
                 len(self.store.api_endpoints), len(self.store.routes),
                 len(self.store.forms))

    async def _handle_form(self, form, route_url: str | None = None) -> None:
        """Phase-3 hook fired during crawl: decide + (maybe) submit a form."""
        # Metadata dedup is global, but a form is an action in a particular UI
        # state. The same selector/action can legitimately trigger different
        # behavior on different routes, so submission dedup includes crawl state.
        route_key = self.store.crawl_key(route_url or self.engine.page.url)
        form_identity = (
            f"{form.ui_selector}::{form.key()}" if form.ui_selector else form.key()
        )
        submission_key = f"{route_key}::{form_identity}"
        if submission_key in self._handled_form_submissions:
            return
        self._handled_form_submissions.add(submission_key)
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

        # Explicit target/user policy can deny a form in any language.
        joined = " ".join(
            str(f.get("name", "")) + " " + str(f.get("id", "")) for f in form.fields
        )
        denial = self._interaction_policy.deny_reason(
            f"{joined} {form.action}"
        )
        if denial:
            form.skip_reason = denial
            log.debug("form skipped (%s): %s", denial, form.action)
            return

        # When authenticated, don't re-submit the login form — it would churn the
        # session and add noise. We already have a valid session from Phase 0.
        if self.authenticated and self._is_login_form(form):
            form.skip_reason = "login form (already authenticated)"
            log.debug("form skipped (already authenticated): %s", form.action)
            return

        # fill (heuristic + LLM if gating says so)
        value_signature = form_value_signature(form)
        cached_values = self._form_value_cache.get(value_signature)
        if cached_values is not None:
            values = dict(cached_values)
            form.filled_by = "cache"
        else:
            values = await fill_form(
                form, self.llm, self.config.llm.form_field_threshold
            )
        log.info("form submit: %s %s (%d fields, filled_by=%s)",
                 form.method.upper(), form.action, len(values), form.filled_by)
        await self._submit_form(form, values)
        if value_signature and form.filled_by == "llm":
            self._form_value_cache[value_signature] = dict(values)

    @staticmethod
    def _is_login_form(form) -> bool:
        """A form containing a password field is treated as a login form."""
        return any(
            str(f.get("type", "")).lower() == "password" for f in form.fields
        )

    async def _submit_form(self, form, values: dict) -> None:
        page = self.engine.page
        await self.rate.acquire()
        observed_requests: list[str] = []
        listener_attached = False

        def record_request(request) -> None:
            observed_requests.append(request.url)

        try:
            form_element = (
                await page.query_selector(form.ui_selector) if form.ui_selector else None
            )

            async def query_control(selector: str, *, page_first: bool = False):
                if not selector:
                    return None
                roots = (page, form_element) if page_first else (form_element, page)
                for root in roots:
                    if root is None:
                        continue
                    try:
                        found = await root.query_selector(selector)
                    except Exception:
                        found = None
                    if found is not None:
                        return found
                return None

            async def control_for(field: dict, value: str = ""):
                name = str(field.get("name") or "")
                field_type = str(field.get("type") or "").lower()
                if field_type == "radio" and name:
                    escaped_name = name.replace("\\", "\\\\").replace('"', '\\"')
                    escaped_value = str(value).replace("\\", "\\\\").replace('"', '\\"')
                    selected = await query_control(
                        f'[name="{escaped_name}"][value="{escaped_value}"]'
                    )
                    if selected is not None:
                        return selected
                selector = str(field.get("selector") or "")
                if selector:
                    return await query_control(selector, page_first=True)
                if name:
                    escaped_name = name.replace("\\", "\\\\").replace('"', '\\"')
                    return await query_control(f'[name="{escaped_name}"]')
                field_id = str(field.get("id") or "")
                if field_id:
                    escaped_id = field_id.replace("\\", "\\\\").replace('"', '\\"')
                    return await query_control(f'[id="{escaped_id}"]', page_first=True)
                return None

            async def apply_values(candidate_values: dict[str, str]) -> None:
                fields_by_key = {
                    field_key(field): field
                    for field in form.fields
                    if field_key(field) and field_is_fillable(field)
                }
                for key, value in candidate_values.items():
                    field = fields_by_key.get(key)
                    if field is None:
                        continue
                    try:
                        field_type = str(field.get("type", "")).lower()
                        tag = str(field.get("tag", "")).lower()
                        el = await control_for(field, str(value))
                        if el is None:
                            continue
                        if field_type == "radio":
                            await el.check()
                        elif field_type == "checkbox":
                            checked = str(value).strip().lower() not in {
                                "", "0", "false", "off", "no", "none",
                            }
                            if checked:
                                await el.check()
                            else:
                                await el.uncheck()
                        elif field_type == "combobox" and tag != "select":
                            # ARIA comboboxes are commonly buttons controlling a
                            # portalled listbox. Pick the first enabled option;
                            # if the popup is not addressable, use its standard
                            # keyboard interaction contract.
                            await el.click()
                            controlled_id = str(field.get("aria_controls") or "")
                            option = None
                            if controlled_id:
                                escaped = controlled_id.replace(
                                    "\\", "\\\\"
                                ).replace('"', '\\"')
                                option = await query_control(
                                    f'[id="{escaped}"] [role="option"]:not([aria-disabled="true"])',
                                    page_first=True,
                                )
                            if option is None:
                                option = await query_control(
                                    '[role="listbox"] [role="option"]:'
                                    'not([aria-disabled="true"])',
                                    page_first=True,
                                )
                            if option is not None:
                                await option.click()
                            else:
                                await el.press("ArrowDown")
                                await el.press("Enter")
                        elif tag == "select" or field_type == "select":
                            try:
                                await el.select_option(str(value))
                            except Exception:
                                # ARIA/custom comboboxes are often editable rather
                                # than native <select> elements.
                                await el.fill(str(value))
                        elif field_type == "file":
                            await el.set_input_files(
                                {
                                    "name": "recon-upload.txt",
                                    "mimeType": "text/plain",
                                    "buffer": b"authorized recon test upload\n",
                                }
                            )
                        else:
                            await el.fill(str(value))
                    except Exception:
                        continue

            async def validation_errors() -> list[dict]:
                errors: list[dict] = []
                for field in form.fields:
                    key = field_key(field)
                    if not key or not field_is_fillable(field):
                        continue
                    el = await control_for(field, str(values.get(key, "")))
                    evaluate = getattr(el, "evaluate", None) if el is not None else None
                    if not callable(evaluate):
                        continue
                    try:
                        result = await evaluate(
                            """el => ({
                              valid: !(el.willValidate) || el.validity.valid,
                              message: el.validationMessage || '',
                              value: ('value' in el ? el.value : el.textContent) || '',
                              validity: el.validity ? {
                                valueMissing: el.validity.valueMissing,
                                typeMismatch: el.validity.typeMismatch,
                                patternMismatch: el.validity.patternMismatch,
                                tooShort: el.validity.tooShort,
                                tooLong: el.validity.tooLong,
                                rangeUnderflow: el.validity.rangeUnderflow,
                                rangeOverflow: el.validity.rangeOverflow,
                                stepMismatch: el.validity.stepMismatch,
                                badInput: el.validity.badInput
                              } : {}
                            })"""
                        )
                    except Exception:
                        continue
                    if isinstance(result, dict) and not result.get("valid", True):
                        errors.append(
                            {
                                "key": key,
                                "message": str(result.get("message") or "invalid"),
                                "value": str(result.get("value") or ""),
                                "validity": result.get("validity") or {},
                            }
                        )
                return errors

            # Observe before filling: modern search/filter controls frequently
            # call the backend from input/change handlers and have no meaningful
            # submit button at all.
            page.on("request", record_request)
            listener_attached = True
            await apply_values(values)
            errors = await validation_errors()
            for _ in range(self.config.llm.max_form_repair_attempts):
                if not errors:
                    break
                repaired = await refine_form_values(form, values, errors, self.llm)
                if not repaired:
                    break
                known_keys = {field_key(field) for field in form.fields}
                values.update(
                    {key: str(value) for key, value in repaired.items() if key in known_keys}
                )
                form.filled_by = "llm"
                await apply_values(values)
                errors = await validation_errors()

            if errors:
                keys = ", ".join(error["key"] for error in errors[:5])
                form.skip_reason = f"client validation failed: {keys}"
                self.store.log_action(
                    ActionLog(
                        kind="submit",
                        target=form.key(),
                        detail=form.action,
                        performed=False,
                        reason=form.skip_reason,
                    )
                )
                return

            submit_error: str | None = None
            # If filling a synthetic form already produced traffic, that is the
            # action we wanted to observe. Do not click a merely-nearby button.
            if not (form.synthetic and observed_requests):
                btn = await query_control(form.submit_selector, page_first=True)
                if btn is None and not form.synthetic:
                    btn = await query_control(
                        'button:not([type]):not([disabled]), '
                        'button[type="submit"]:not([disabled]), '
                        'input[type="submit"]:not([disabled]), '
                        'input[type="image"]:not([disabled]), '
                        '[role="button"][aria-disabled="false"]'
                    )
                if btn:
                    try:
                        await btn.click(timeout=3000)
                    except Exception as exc:
                        submit_error = type(exc).__name__
                elif form.synthetic:
                    # Enter is the browser-native commit gesture for standalone
                    # one-line fields. Never do this for multiline controls.
                    target = next(
                        (
                            field
                            for field in form.fields
                            if field_is_fillable(field)
                            and str(field.get("tag") or "").lower()
                            not in {"textarea"}
                            and str(field.get("type") or "").lower()
                            not in {"contenteditable"}
                        ),
                        None,
                    )
                    control = await control_for(target) if target else None
                    press = getattr(control, "press", None) if control is not None else None
                    if callable(press):
                        try:
                            await press("Enter")
                        except Exception as exc:
                            submit_error = type(exc).__name__
                else:
                    evaluate = getattr(form_element, "evaluate", None)
                    if callable(evaluate):
                        await evaluate(
                            """form => {
                              if (typeof form.requestSubmit === 'function') form.requestSubmit();
                              else form.dispatchEvent(new Event('submit', {bubbles:true,cancelable:true}));
                            }"""
                        )
                    else:
                        await page.keyboard.press("Enter")
            await self.engine.wait_settled()

            if observed_requests:
                form.submitted = True
                form.skip_reason = None
                self.store.log_action(
                    ActionLog(kind="submit", target=form.key(), detail=form.action)
                )
            else:
                form.skip_reason = (
                    f"submit error: {submit_error}"
                    if submit_error
                    else "submit produced no network request"
                )
                self.store.log_action(
                    ActionLog(
                        kind="submit",
                        target=form.key(),
                        detail=form.action,
                        performed=False,
                        reason=form.skip_reason,
                    )
                )
        except Exception as exc:
            form.skip_reason = f"submit error: {type(exc).__name__}"
            self.store.log_action(
                ActionLog(kind="submit", target=form.key(), detail=form.action,
                          performed=False, reason=form.skip_reason)
            )
        finally:
            if listener_attached:
                try:
                    page.remove_listener("request", record_request)
                except Exception:
                    pass

    # --- Phase 3: selective agent -------------------------------------------

    async def _phase3_agent(self) -> None:
        if not self.llm.enabled:
            log.info("phase 3: skipped (LLM disabled)")
            return
        log.info("phase 3: LLM enrichment (%s)", self.config.llm.model)
        # Use the base-page snapshot. The browser may finish Phase 2 on an
        # unrelated route, so reading it here would mislabel the target entry.
        if self._base_visible_text and self._base_auth_surface:
            self._auth_classification = await classify_auth(
                self._base_visible_text, self.llm
            )
            self.store.log_action(
                ActionLog(
                    kind="navigate",
                    target="auth-classify",
                    detail=str(self._auth_classification.get("type")),
                )
            )
        elif self._base_visible_text:
            self._auth_classification = {
                "type": "none",
                "fields": [],
                "strategy": "no credential surface observed on the base page",
            }

        # Only semantic API inventory is enriched. Documents, navigations, and
        # static assets keep their observed facts without spending LLM budget.
        if not self.llm.budget_exceeded():
            actionable = [
                ep
                for ep in self.store.api_endpoints
                if self.store.endpoint_kind(ep) in {"api", "candidate"}
            ]
            mapping = await enrich_endpoints(actionable, self.llm)
            applied = 0
            for ep in actionable:
                if ep.key() in mapping:
                    ep.enrichment = mapping[ep.key()]
                    ep.category = ep.enrichment["category"]
                    applied += 1
            self._llm_enriched_endpoints = applied
            log.info("phase 3 done: enriched %d/%d actionable endpoints (%d LLM calls, %d tokens)",
                     applied, len(actionable), self.llm.calls,
                     self.llm.tokens_used)

    # --- finish / report -----------------------------------------------------

    def _stop_at(self, phase: int) -> bool:
        return self.config.stop_after_phase is not None and self.config.stop_after_phase <= phase

    async def _finish(self) -> dict:
        await self.engine.stop()
        await self.llm.close()
        meta = self._build_meta()
        export = {
            **self.store.export(),
            "state_graph": self._state_graph_export,
        }
        out_dir = self.config.output_dir
        if self.config.output_per_run:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(out_dir, stamp)
        json_path, md_path = write_reports(
            self.store,
            self.config,
            meta,
            out_dir,
            extra_export={"state_graph": self._state_graph_export},
        )
        log.info("report written: %s", md_path)
        return {
            "export": export,
            "meta": meta,
            "json_path": json_path,
            "md_path": md_path,
        }

    def _build_meta(self) -> dict:
        duration = (
            round(time.monotonic() - self._run_started_monotonic, 3)
            if self._run_started_monotonic is not None
            else None
        )
        return {
            "target": self.config.target_url,
            "scope_hosts": self.config.scope.hosts,
            "mode": "safe" if self.config.safety.safe_mode else "aggressive",
            "authenticated": self.authenticated,
            "auth_user": self.config.auth.username if self.authenticated else None,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "started_at": (
                self._run_started_at.isoformat(timespec="seconds")
                if self._run_started_at is not None
                else None
            ),
            "duration_seconds": duration,
            "pages_visited": self._pages_visited,
            "family_targets_skipped": self._family_targets_skipped,
            "interaction_time_budget_hits": self._interaction_time_budget_hits,
            "low_yield_page_stops": self._low_yield_page_stops,
            "state_graph": self._state_graph_export.get("stats", {}),
            "crawl_stop_reason": self._crawl_stop_reason,
            "max_pages": self.config.budget.max_pages,
            "rate_limit_rps": self.config.effective_rate_limit_rps,
            "llm_enabled": self.llm.enabled,
            "llm_calls": self.llm.calls,
            "llm_tokens": self.llm.tokens_used,
            "llm_request_attempts": self.llm.request_attempts,
            "llm_failures": self.llm.failures,
            "llm_last_error": self.llm.last_error,
            "llm_js_enrichment_calls": self._llm_js_calls,
            "llm_enriched_endpoints": self._llm_enriched_endpoints,
            "auth_classification": self._auth_classification,
        }
