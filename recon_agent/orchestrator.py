"""ReconOrchestrator — the phase-driven state machine (plan §8).

Ties every layer together:

  Phase 0  Boot            : scope, browser up, init-script injected
  Phase 1  Passive recon   : base page, collectors, configured documents, JS evidence
  Phase 2  Public crawl   : navigation, DOM extraction, normalization
  Phase 3  Enrichment     : optional endpoint annotations
  Phase 4  Report          : export JSON + Markdown

Collection runs without an LLM by default. Enabling it adds JS candidates and
endpoint annotations; neither is used to choose browser interactions.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from datetime import datetime, timezone
from hashlib import sha256
from urllib.parse import urljoin, urlsplit

from .agent.classifier import enrich_endpoints
from .agent.client import LLMClient
from .agent.js_extractor import (
    has_unresolved_request_construction,
    llm_extract_endpoints,
    regex_extract_absolute_urls,
    regex_extract_endpoints,
    regex_extract_requests,
)
from .browser.collectors import drain_init_calls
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
from .safety.rate_limit import RateLimiter
from .safety.scope import ScopeGuard
from .store.endpoint_store import EndpointStore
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
        self._scanned_script_urls: set[str] = set()
        self._scanned_inline_hashes: set[str] = set()
        self._seen_sitemaps: set[str] = set()
        self._llm_js_calls = 0
        self._llm_js_started_monotonic: float | None = None
        self._llm_enriched_endpoints = 0
        self._discovered_seeds: list[str] = []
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
        if self.config.auth.enabled or self.config.safety.require_auth:
            raise ValueError("login is paused; run with an anonymous crawl config")
        self._run_started_at = datetime.now(timezone.utc)
        self._run_started_monotonic = time.monotonic()
        log.info("recon start: target=%s mode=%s", self.config.target_url,
                 self.config.crawl_mode)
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
            await self.llm.close()
            raise

    # --- Phase 0 -------------------------------------------------------------

    async def _phase0_boot(self) -> None:
        log.info("phase 0: boot — launching browser (headless=%s)", self.config.headless)
        await self.engine.start()
        await self._load_robots_rules()

    async def _load_robots_rules(self) -> None:
        """Load robots policy for every explicitly configured target origin."""
        if not self.config.scope.respect_robots:
            return

        target = urlsplit(self.config.target_url)
        origins: list[str] = [f"{target.scheme}://{target.netloc}"]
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
        await self.rate.acquire()
        await self.engine.goto(self.config.target_url)
        await drain_init_calls(self.engine.page, self.store, self.scope)
        # Probe common discovery documents, but only record responses whose
        # content validates. Many SPAs return their index HTML with 200 for every
        # unknown path; treating those as Swagger/GraphQL creates false positives.
        found_paths = 0
        probe_paths = list(dict.fromkeys(self.config.policy.passive_probe_paths))
        for path in probe_paths:
            url = urljoin(self.config.target_url, path)
            if not self.scope.in_scope(url):
                continue
            await self.rate.acquire()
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
        self._seen_sitemaps.add(url)
        self.store.add_api("GET", url, resource_type="document", source="network")
        if kind == "sitemapindex":
            if depth >= 2:
                return True
            for nested_url in locations:
                if len(self._seen_sitemaps) >= _MAX_SITEMAP_FILES:
                    break
                if nested_url in self._seen_sitemaps:
                    continue
                if not self.scope.in_scope(nested_url):
                    continue
                self._seen_sitemaps.add(nested_url)
                await self.rate.acquire()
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
            except asyncio.TimeoutError:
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

    # --- Phase 2: public crawl ----------------------------------------------

    async def _phase2_crawl(self) -> None:
        log.info("phase 2: crawl (max_pages=%d, max_depth=%d)",
                 self.config.budget.max_pages, self.config.budget.max_depth)
        navigator = SpaNavigator(self.engine, self.store, self.config, self.rate)
        seeds = _sample_sitemap_seeds(
            self._discovered_seeds,
            total_limit=self.config.budget.max_sitemap_urls,
            per_template=self.config.budget.max_sitemap_urls_per_template,
            threshold=self.config.budget.max_distinct_per_segment,
        )
        seeds = list(dict.fromkeys(seeds)) or None
        if self._discovered_seeds:
            log.info(
                "phase 2: selected %d/%d sitemap URL(s) across URL families",
                len(seeds or []),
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
        # were explored. Already-scanned scripts are skipped, so this stays cheap.
        await self._scan_js_bundles()
        log.info("phase 2 done: %d api endpoints, %d routes, %d forms",
                 len(self.store.api_endpoints), len(self.store.routes),
                 len(self.store.forms))

    # --- Phase 3: selective agent -------------------------------------------

    async def _phase3_agent(self) -> None:
        if not self.llm.enabled:
            log.info("phase 3: skipped (LLM disabled)")
            return
        log.info("phase 3: LLM enrichment (%s)", self.config.llm.model)
        # Use the base-page snapshot. The browser may finish Phase 2 on an
        # unrelated route, so reading it here would mislabel the target entry.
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
            os.makedirs(out_dir, exist_ok=True)
            out_dir = tempfile.mkdtemp(prefix=f"{stamp}_", dir=out_dir)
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
            "mode": self.config.crawl_mode,
            "authenticated": False,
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
        }
