"""SPA navigation engine (plan §6.4) — the hard core of the crawl.

A SPA changes app state in-place; you cannot just goto() each link. The crawler
uses a novelty-prioritized queue from a known base state:

  1. Return to base state (reload the base route, wait for settle).
  2. Snapshot the clickable elements (via dom_extract) and the route baseline.
  3. For each unvisited clickable allowed by DOM semantics and user policy:
        click -> wait for settle -> diff new API calls & routes -> record.
  4. Restore: history.back()/reload base; hard-reload if state is lost.
  5. Newly discovered routes are queued with exact state identity; learned URL
     family fingerprints affect priority and eventual pruning, not identity.

Page, interaction, and failure budgets make this converge. Every interaction is
followed by a fresh DOM snapshot so stale controls and overlays cannot create a
click/scroll loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from ..config import ReconConfig
from ..logsetup import get_logger
from ..safety.guards import InteractionPolicy
from ..safety.rate_limit import RateLimiter
from ..store.endpoint_store import EndpointStore
from ..store.models import ActionLog
from ..store.normalize import has_repeating_segments, is_static_asset
from .collectors import drain_init_calls, drain_routes
from .dom_extract import extract_interactions, parse_forms
from .state_graph import StateGraph
from .url_families import StateFingerprint, UrlFamilyTracker, target_identity

log = get_logger("crawl")

_MAX_SCROLL_PASSES = 2

_CLICK_OK = "ok"
_CLICK_FAILED = "failed"
_CLICK_TARGET_CLOSED = "target_closed"

_SOURCE_PRIORITY = {"base": -1, "live": 0, "seed": 1}


@dataclass(frozen=True)
class _QueuedTarget:
    url: str
    depth: int
    source: str
    parent: str
    serial: int


class SpaNavigator:
    def __init__(
        self,
        engine,
        store: EndpointStore,
        config: ReconConfig,
        rate_limiter: RateLimiter,
        on_form=None,
    ):
        self.engine = engine
        self.store = store
        self.config = config
        self.rate = rate_limiter
        # on_form(form) -> awaitable: called for each discovered form (Phase 3 hook)
        self.on_form = on_form
        self._interaction_policy = InteractionPolicy.from_config(
            self.config.safety, self.config.policy
        )
        self._pages_visited = 0
        self._clicked_interactions: set[str] = set()
        self._handled_forms: set[str] = set()
        self._escaped_modals: set[str] = set()
        self._modal_close_attempts: dict[str, int] = {}
        self._abort_crawl = False
        self._stop_reason = ""
        self._family_tracker = UrlFamilyTracker(
            min(
                self.config.budget.max_distinct_per_segment,
                max(2, self.config.budget.max_pages_per_url_template + 1),
            )
        )
        self._visited_targets: list[str] = []
        self._family_skip_events: list[str] = []
        self._family_quota_events: list[str] = []
        self._reported_unconverged_families: set[tuple] = set()
        self._family_failures: dict[tuple, int] = {}
        self._passive_only_families: set[tuple] = set()
        self._family_targets_skipped = 0
        self._interaction_time_budget_hits = 0
        self._low_yield_page_stops = 0
        self._crawl_started_monotonic: float | None = None
        self._queue_serial = 0
        self.state_graph = StateGraph()

    @property
    def page(self):
        return self.engine.page

    @property
    def pages_visited(self) -> int:
        return self._pages_visited

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    @property
    def family_targets_skipped(self) -> int:
        return self._family_targets_skipped

    @property
    def interaction_time_budget_hits(self) -> int:
        return self._interaction_time_budget_hits

    @property
    def low_yield_page_stops(self) -> int:
        return self._low_yield_page_stops

    async def crawl(self, base_url: str, seeds: list[str] | None = None) -> None:
        """Explore routes from ``base_url`` with family-state novelty priority.

        `seeds` are extra start URLs (e.g. a post-login landing page) queued at
        depth 0 alongside base_url, so an authenticated area is explored even
        when it isn't linked from the public entry point.
        """
        # Queue priority is recomputed from observed family-state novelty at
        # every pop. Live discoveries win ties over passive seeds, but neither a
        # sitemap backlog nor a huge live family can monopolize the crawl.
        self._crawl_started_monotonic = time.monotonic()
        all_start_targets = [base_url, *(seeds or [])]
        self._family_tracker.observe(all_start_targets)
        admitted_seeds = self._admit_family_targets(
            [s for s in (seeds or []) if s and s != base_url]
        )
        queue: list[_QueuedTarget] = []
        seen_targets: set[str] = set()
        scheduled_targets: set[str] = set()
        self._enqueue_target(
            queue,
            scheduled_targets,
            base_url,
            depth=0,
            source="base",
            parent=base_url,
        )
        for seed in admitted_seeds:
            self._enqueue_target(
                queue,
                scheduled_targets,
                seed,
                depth=0,
                source="seed",
                parent=base_url,
            )

        while (
            queue
            and not self._abort_crawl
            and self._pages_visited < self.config.budget.max_pages
        ):
            crawl_seconds = self.config.budget.max_crawl_seconds
            if (
                crawl_seconds > 0
                and self._crawl_started_monotonic is not None
                and time.monotonic() - self._crawl_started_monotonic >= crawl_seconds
            ):
                self._stop_reason = f"crawl time budget exhausted ({crawl_seconds:g}s)"
                log.warning(self._stop_reason)
                break
            queued = self._pop_novel_target(queue)
            target, depth = queued.url, queued.depth
            if depth > self.config.budget.max_depth:
                continue
            target_key = target_identity(target)
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            if not self.engine.scope.in_scope(target):
                continue
            if not self.engine.scope.allowed_by_robots(target):
                continue
            if is_static_asset(target):
                log.debug("skip non-page resource: %s", target)
                continue
            if target != base_url:
                # Queue sources can evolve independently (live routes, links,
                # sitemap hints, auth seeds). Make observation at consumption an
                # invariant instead of trusting every producer to remember it.
                # Set-based cardinality tracking makes this idempotent with the
                # eager batch observation performed at enqueue time.
                self._family_tracker.observe([target])
                if self._should_skip_equivalent_target(target):
                    self._family_targets_skipped += 1
                    self._family_skip_events.append(target)
                    log.debug("skip state-equivalent URL-family sibling: %s", target)
                    continue

            if not await self._ensure_page():
                self._abort_closed_browser(target)
                break

            await self.rate.acquire()
            log.info("→ visit %s  (depth %d, %d/%d pages)", target, depth,
                     self._pages_visited + 1, self.config.budget.max_pages)
            request_marker = self._collector_mark()
            try:
                await self._visit_base(target)
            except Exception as exc:
                if self._is_target_closed_error(exc):
                    if await self._ensure_page():
                        try:
                            await self._visit_base(target)
                        except Exception as retry_exc:
                            exc = retry_exc
                        else:
                            exc = None
                    else:
                        self._abort_closed_browser(target)
                        break
                if exc is None:
                    pass
                else:
                    reason = f"navigation error: {type(exc).__name__}"
                    log.warning("skip %s (%s)", target, reason)
                    self.store.log_action(
                        ActionLog(
                            kind="navigate",
                            target=target,
                            performed=False,
                            reason=reason,
                        )
                    )
                    continue
            self._pages_visited += 1
            self._visited_targets.append(target)

            # the actual settled URL is our base state for restore comparisons
            base_state = self.page.url
            await self._record_route_triggers(base_state, request_marker)

            blocking_reason = self._blocking_stop_reason()
            if blocking_reason:
                self._abort_for_policy(base_state, blocking_reason)
                break

            # harvest forms + clickables at this route
            new_routes = await self._explore_current(base_state, depth)
            candidate_targets: list[str] = []
            for r in new_routes:
                full = self._to_navigable(r, base_state)
                if (
                    full
                    and target_identity(full) not in seen_targets
                    and target_identity(full) not in scheduled_targets
                ):
                    candidate_targets.append(full)
            for full in self._admit_family_targets(
                list(dict.fromkeys(candidate_targets))
            ):
                self._enqueue_target(
                    queue,
                    scheduled_targets,
                    full,
                    depth=depth + 1,
                    source="live",
                    parent=base_state,
                )

        if not self._stop_reason:
            if self._pages_visited >= self.config.budget.max_pages:
                self._stop_reason = "page budget exhausted"
            else:
                self._stop_reason = "converged"

    def _enqueue_target(
        self,
        queue: list[_QueuedTarget],
        scheduled_targets: set[str],
        target: str,
        *,
        depth: int,
        source: str,
        parent: str,
    ) -> None:
        identity = target_identity(target)
        if identity in scheduled_targets:
            return
        scheduled_targets.add(identity)
        self._queue_serial += 1
        queue.append(
            _QueuedTarget(
                url=target,
                depth=depth,
                source=source,
                parent=parent,
                serial=self._queue_serial,
            )
        )
        if target != parent:
            self.state_graph.add_edge(parent, target, source)

    def _pop_novel_target(self, queue: list[_QueuedTarget]) -> _QueuedTarget:
        """Pop the target whose learned family has the fewest state samples."""
        sample_counts = self._family_tracker.family_sample_counts()

        def priority(item: _QueuedTarget) -> tuple[int, int, int, int]:
            samples = sample_counts.get(self._family_tracker.shape(item.url), 0)
            return (
                samples,
                _SOURCE_PRIORITY.get(item.source, 2),
                item.depth,
                item.serial,
            )

        index = min(range(len(queue)), key=lambda value: priority(queue[value]))
        return queue.pop(index)

    async def _visit_base(self, url: str) -> None:
        """Navigate to a route, handling the three SPA cases correctly.

        - Hash-routing (URL has a #fragment): the fragment IS the route. Load the
          shell document if needed, then assign location.hash so the app's
          `hashchange` listener fires (a plain goto to a fragment-only-different
          URL does not reliably re-run the router).
        - Plain server route / shell: goto.
        - In-app absolute path: pushState + popstate.
        """
        if url.startswith(("http://", "https://")):
            parsed = urlparse(url)
            if parsed.fragment:
                shell = f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"
                if parsed.query:
                    shell += "?" + parsed.query
                if self.page.url.split("#")[0] != shell:
                    await self.engine.goto(shell)
                frag = parsed.fragment
                hash_val = frag if frag.startswith("#") else "#" + frag
                await self.page.evaluate("(h) => { location.hash = h; }", hash_val)
                await self.engine.wait_settled()
            else:
                await self.engine.goto(url)
        elif url.startswith("#"):
            await self.page.evaluate("(h) => { location.hash = h; }", url)
            await self.engine.wait_settled()
        else:
            await self.page.evaluate(
                "(p) => { history.pushState({}, '', p); "
                "window.dispatchEvent(new PopStateEvent('popstate')); }",
                url,
            )
            await self.engine.wait_settled()

    async def _explore_current(self, base_state: str, depth: int) -> list[str]:
        """Extract interactions at the current state, click safe clickables, diff.

        `base_state` is the route we are exploring; any interaction that navigates
        away (a form submit, a link-like button) is followed by a restore to this
        state, so (a) the landed API URL is not mis-recorded as a UI route and
        (b) the next interaction operates on the correct page, not a stale one.
        """
        if not await self._ensure_page():
            self._abort_closed_browser(base_state)
            return []
        if not await self._at_base(base_state):
            await self._restore(base_state)
            if self._abort_crawl:
                return []
        raw = await extract_interactions(self.page)
        if not raw.get("active_modal"):
            await self._reveal_lazy_content()
            raw = await extract_interactions(self.page)
        state_fingerprint = StateFingerprint.from_interactions(raw)
        discovered: list[str] = []
        family = self._family_tracker.shape(base_state)
        passive_only = (
            family in self._passive_only_families
            and self._family_tracker.is_equivalent_family(
                base_state,
                min_samples=self.config.budget.min_state_samples_per_family,
                similarity_threshold=self.config.budget.state_similarity_threshold,
                consensus_ratio=self.config.budget.state_consensus_ratio,
            )
        )

        failure_count = 0
        no_discovery_count = 0
        page_started_monotonic = time.monotonic()
        max_interactions = max(0, self.config.budget.max_interactions_per_page)
        max_failures = max(
            1, self.config.budget.max_consecutive_interaction_failures
        )

        # One interaction per fresh snapshot is the central convergence rule:
        # after a modal, route transition, re-render, or failed click we never
        # continue walking stale ElementHandles from an earlier UI state.
        for _ in range(max_interactions):
            page_seconds = self.config.budget.max_interaction_seconds_per_page
            if (
                page_seconds > 0
                and time.monotonic() - page_started_monotonic >= page_seconds
            ):
                self._interaction_time_budget_hits += 1
                log.debug(
                    "interaction time budget exhausted on %s (%gs)",
                    base_state,
                    page_seconds,
                )
                break
            if not await self._ensure_page():
                self._abort_closed_browser(base_state)
                break
            if not await self._at_base(base_state):
                await self._restore(base_state)
                if self._abort_crawl:
                    break
                raw = await extract_interactions(self.page)

            await drain_init_calls(self.page, self.store, self.engine.scope)
            discovered.extend(await drain_routes(self.page, self.store))

            for candidate in raw.get("api_endpoints", []):
                candidate_text = str(candidate)
                if "..." in candidate_text or "…" in candidate_text:
                    continue
                full = urljoin(self.page.url, candidate_text)
                if self.engine.scope.in_scope(full) and self.engine.scope.allowed_by_robots(full):
                    self.store.add_api("GET", full, source="dom_attr")

            for link in raw.get("links", []):
                href = self._link_candidate(link)
                if href:
                    discovered.append(href)

            # Store all form metadata, but only operate visible forms in the
            # current interaction scope. A modal blocks background forms.
            raw_forms = raw.get("forms", [])
            forms = parse_forms(raw, action_base=self.page.url)
            for form in forms:
                self.store.add_form(form)

            if passive_only:
                log.debug("passive-only exploration for unstable URL family: %s", base_state)
                break

            active_modal = raw.get("active_modal")
            candidate = self._next_button(raw, base_state) if active_modal else None
            if active_modal and candidate is None:
                if await self._dismiss_modal_with_escape(active_modal, base_state):
                    raw = await extract_interactions(self.page)
                    failure_count = 0
                    continue
                # If Escape is unsupported, consider remaining controls inside
                # the modal. The normal safety guard still blocks commercial or
                # mutating actions; benign "Continue"-style controls can reveal
                # deeper UI/API states across custom modal implementations.
                candidate = self._next_button(
                    raw,
                    base_state,
                    allow_non_close_modal=True,
                )
                if candidate is None:
                    log.warning(
                        "modal could not be dismissed; stop interactions on %s",
                        base_state,
                    )
                    break

            # On an unobstructed page, handle forms before ordinary buttons so
            # a route with many controls cannot starve form endpoint discovery.
            if not active_modal and self.on_form is not None:
                form_pair = None
                form_interaction_key = ""
                for form_raw, form in zip(raw_forms, forms, strict=False):
                    if self._is_global_selector(form.ui_selector):
                        key = f"global::form::{form.ui_selector}::{form.key()}"
                    else:
                        key = (
                            f"{self.store.crawl_key(base_state)}::form::"
                            f"{form.ui_selector}::{form.key()}"
                        )
                    if (
                        form_raw.get("visible", True)
                        and form_raw.get("enabled", True)
                        and key not in self._handled_forms
                    ):
                        form_pair = (form_raw, form)
                        form_interaction_key = key
                        break
                if form_pair is not None:
                    _, form = form_pair
                    self._handled_forms.add(form_interaction_key)
                    request_marker = self._collector_mark()
                    await self.on_form(self.store.add_form(form), base_state)
                    await self._record_route_triggers(base_state, request_marker)
                    if not await self._at_base(base_state):
                        await self._restore(base_state)
                    raw = await extract_interactions(self.page)
                    continue

            if candidate is None and not active_modal:
                candidate = self._next_button(raw, base_state)

            if candidate is not None:
                btn, interaction_key = candidate
                selector = str(btn["selector"])
                text = ((btn.get("text") or "") + " " + (btn.get("aria") or "")).strip()
                self._clicked_interactions.add(interaction_key)
                if btn.get("is_modal_close") and active_modal:
                    signature = self._modal_state_key(active_modal, base_state)
                    self._modal_close_attempts[signature] = (
                        self._modal_close_attempts.get(signature, 0) + 1
                    )
                if self.config.safety.safe_mode and (
                    btn.get("is_auth_action")
                    or (
                        raw.get("auth_surface")
                        and not btn.get("is_modal_close")
                    )
                ):
                    skip, reason = True, "authentication"
                else:
                    skip, reason = self._interaction_policy.decide(
                        text,
                        structurally_non_mutating=bool(
                            btn.get("is_modal_close")
                            or btn.get("is_navigation_control")
                        ),
                    )
                if skip:
                    self.store.log_action(
                        ActionLog(
                            kind="click",
                            target=selector,
                            detail=text,
                            performed=False,
                            reason=reason,
                        )
                    )
                    raw = await extract_interactions(self.page)
                    continue

                request_marker = self._collector_mark()
                discovery_before = self.store.discovery_signal_count
                outcome = await self._safe_click(selector, text)
                if outcome == _CLICK_TARGET_CLOSED:
                    if not await self._ensure_page():
                        self._abort_closed_browser(base_state)
                        break
                    await self._restore(base_state)
                    failure_count += 1
                elif outcome == _CLICK_FAILED:
                    failure_count += 1
                else:
                    failure_count = 0
                    self.state_graph.add_edge(
                        base_state,
                        self.page.url or base_state,
                        "interaction",
                        selector,
                    )
                    await drain_init_calls(self.page, self.store, self.engine.scope)
                    discovered.extend(await drain_routes(self.page, self.store))
                    await self._record_route_triggers(base_state, request_marker)
                    if not await self._at_base(base_state):
                        await self._restore(base_state)

                    if self.store.discovery_signal_count > discovery_before:
                        no_discovery_count = 0
                    else:
                        no_discovery_count += 1
                        no_discovery_limit = max(
                            0,
                            self.config.budget.max_consecutive_no_discovery_interactions,
                        )
                        if no_discovery_limit and no_discovery_count >= no_discovery_limit:
                            self._low_yield_page_stops += 1
                            log.debug(
                                "stop low-yield interactions on %s after %d dry clicks",
                                base_state,
                                no_discovery_count,
                            )
                            break

                if failure_count >= max_failures:
                    failed_family = self._family_tracker.shape(base_state)
                    self._family_failures[failed_family] = (
                        self._family_failures.get(failed_family, 0) + 1
                    )
                    family_failure_limit = max(
                        1, self.config.budget.max_failed_pages_per_template
                    )
                    if self._family_failures[failed_family] >= family_failure_limit:
                        self._passive_only_families.add(failed_family)
                    log.warning(
                        "stop interactions on %s after %d consecutive failures",
                        base_state,
                        failure_count,
                    )
                    break
                raw = await extract_interactions(self.page)
                continue

            if candidate is None:
                break

        self._family_tracker.record_state(base_state, state_fingerprint)
        self.state_graph.record_state(
            base_state,
            self._family_tracker.shape(base_state),
            state_fingerprint,
        )
        return discovered

    @staticmethod
    def _is_global_selector(selector: str) -> bool:
        value = (selector or "").lower()
        return any(token in value for token in ("header", "nav", "footer"))

    def _collector_mark(self) -> int:
        collector = getattr(self.engine, "collector", None)
        mark = getattr(collector, "mark", None)
        return int(mark()) if callable(mark) else 0

    async def _record_route_triggers(self, route: str, marker: int) -> None:
        collector = getattr(self.engine, "collector", None)
        keys_since = getattr(collector, "keys_since", None)
        if not callable(keys_since):
            return
        triggers = keys_since(marker)
        endpoint_by_key = {endpoint.key(): endpoint for endpoint in self.store.api_endpoints}
        triggers = [
            key
            for key in triggers
            if (
                (endpoint := endpoint_by_key.get(key)) is not None
                and endpoint.resource_type != "document"
                and not self.store.is_navigation_endpoint(endpoint)
                and not any(is_static_asset(value) for value in endpoint.raw_examples)
            )
        ]
        if triggers:
            parsed = urlparse(route)
            route_path = parsed.path or "/"
            if parsed.query:
                route_path += "?" + parsed.query
            if parsed.fragment:
                fragment = parsed.fragment
                router_hash = fragment.startswith(("/", "!"))
                target_exists = False
                if not router_hash:
                    try:
                        target_exists = bool(
                            await self.page.evaluate(
                                "(id) => Boolean(document.getElementById(id) || "
                                "document.getElementsByName(id).length)",
                                fragment,
                            )
                        )
                    except Exception:
                        pass
                if router_hash or not target_exists:
                    route_path += "#" + fragment
            self.store.add_route(route_path, discovered_via="visit", triggers=triggers)

    def _admit_family_targets(self, targets: list[str]) -> list[str]:
        """Learn candidate URL structure without treating it as equivalence."""
        if not targets:
            return []
        self._family_tracker.observe(targets)
        return targets

    def _should_skip_equivalent_target(self, target: str) -> bool:
        """Prune only after URL shape and observed UI state both agree."""
        family = self._family_tracker.shape(target)
        visited_count = sum(
            self._family_tracker.shape(previous) == family
            for previous in self._visited_targets
        )
        if visited_count < max(1, self.config.budget.max_pages_per_url_template):
            return False

        sample_count, largest_cluster, required_consensus = (
            self._family_tracker.equivalence_stats(
                target,
                min_samples=self.config.budget.min_state_samples_per_family,
                similarity_threshold=self.config.budget.state_similarity_threshold,
                consensus_ratio=self.config.budget.state_consensus_ratio,
            )
        )
        if largest_cluster < required_consensus:
            if family not in self._reported_unconverged_families:
                self._reported_unconverged_families.add(family)
                log.info(
                    "URL family remains open after quota: shape=%s "
                    "visited=%d samples=%d consensus=%d/%d",
                    family,
                    visited_count,
                    sample_count,
                    largest_cluster,
                    required_consensus,
                )
            return False

        previous_quota_events = sum(
            self._family_tracker.shape(previous) == family
            for previous in self._family_quota_events
        )
        self._family_quota_events.append(target)
        probe_interval = max(0, self.config.budget.family_probe_interval)
        # A periodic probe lets a late outlier disprove equivalence and reopen
        # the family. Count every post-quota decision, including probes; counting
        # only skips would leave the counter stuck at the first probe boundary
        # and accidentally admit every subsequent sibling.
        return not (
            probe_interval
            and (previous_quota_events + 1) % probe_interval == 0
        )

    def _blocking_stop_reason(self) -> str:
        collector = getattr(self.engine, "collector", None)
        if collector is None:
            return ""
        if (
            self.config.budget.stop_on_challenge
            and getattr(collector, "challenge_detected", False)
        ):
            url = getattr(collector, "challenge_url", None) or "unknown challenge"
            return f"anti-automation challenge detected: {url}"
        threshold = max(0, self.config.budget.max_consecutive_blocked_pages)
        streak = int(getattr(collector, "consecutive_blocked_documents", 0) or 0)
        if threshold and streak >= threshold:
            return f"{streak} consecutive blocked page responses"
        return ""

    def _abort_for_policy(self, target: str, reason: str) -> None:
        self._abort_crawl = True
        self._stop_reason = reason
        log.warning("crawl stopped at %s: %s", target, reason)
        self.store.log_action(
            ActionLog(kind="navigate", target=target, performed=False, reason=reason)
        )

    def _next_button(
        self,
        raw: dict,
        base_state: str,
        *,
        allow_non_close_modal: bool = False,
    ) -> tuple[dict, str] | None:
        """Choose one visible control from the current DOM interaction scope."""
        active_modal = raw.get("active_modal")
        buttons = []
        for btn in raw.get("buttons", []):
            if btn.get("submits_form") or not btn.get("selector"):
                continue
            if not btn.get("visible", True) or not btn.get("enabled", True):
                continue
            if active_modal:
                if not btn.get("in_active_modal"):
                    continue
                if not btn.get("is_modal_close") and not allow_non_close_modal:
                    continue

            selector = str(btn["selector"])
            if btn.get("is_modal_close") and active_modal:
                signature = self._modal_state_key(active_modal, base_state)
                if self._modal_close_attempts.get(signature, 0) >= 2:
                    continue
                interaction_key = f"modal::{signature}::{selector}"
            else:
                interaction_key = (
                    selector
                    if btn.get("global_control")
                    else f"{self.store.crawl_key(base_state)}::{selector}"
                )
                if interaction_key in self._clicked_interactions:
                    continue
            buttons.append((btn, interaction_key))

        buttons.sort(key=lambda item: not item[0].get("is_modal_close", False))
        return buttons[0] if buttons else None

    def _modal_state_key(self, modal: dict, base_state: str) -> str:
        """Scope modal convergence attempts to the route being explored."""
        signature = str(modal.get("signature") or modal.get("selector") or "modal")
        return f"{self.store.crawl_key(base_state)}::{signature}"

    def _link_candidate(self, link: dict) -> str | None:
        """Return a navigable link state, excluding ordinary document anchors.

        Plain ``#name`` links are ambiguous: they may be old-style SPA routes or
        headings in a long article. DOM extraction resolves that ambiguity by
        checking for a matching id/name. Cross-document section links are
        collapsed to the document URL so one article is crawled once, not once
        per heading. Explicit ``#/`` and ``#!`` router links are always retained.
        """
        if link.get("is_content_anchor"):
            return None
        if link.get("is_cross_document_anchor") and link.get("document_href"):
            return str(link["document_href"])
        href = link.get("href")
        if not href:
            return None

        href = str(href)
        attrs = link.get("attrs") or {}
        explicit_href = attrs.get("href")
        router_href = attrs.get("router-link") or attrs.get("routerlink")
        # Router directives on non-anchor controls often have no rendered href.
        # In a hash-routed application an absolute directive such as `/search`
        # denotes `#/search`, not the server document `/search`. Learn that mode
        # from the current/configured URL instead of naming framework routes.
        if not explicit_href and router_href == href and href.startswith("/"):
            current_url = str(getattr(self.page, "url", "") or "")
            current_fragment = urlparse(current_url).fragment
            configured_fragment = urlparse(self.config.target_url).fragment
            router_fragment = current_fragment or configured_fragment
            if router_fragment.startswith("!"):
                return "#!" + href
            if router_fragment.startswith("/"):
                return "#" + href
        return href

    async def _reveal_lazy_content(self) -> None:
        """Perform a bounded bottom scroll to trigger common lazy-load handlers."""
        try:
            for _ in range(_MAX_SCROLL_PASSES):
                metrics = await self.page.evaluate(
                    "() => ({height: document.documentElement.scrollHeight, "
                    "viewport: window.innerHeight})"
                )
                if metrics["height"] <= metrics["viewport"]:
                    break
                before = metrics["height"]
                await self.page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
                await self.page.wait_for_timeout(100)
                after = await self.page.evaluate("() => document.documentElement.scrollHeight")
                if after <= before:
                    break
            await self.page.evaluate("() => window.scrollTo(0, 0)")
        except Exception:
            # Scrolling is opportunistic and must not break route exploration.
            pass

    async def _ensure_page(self) -> bool:
        """Return whether the engine currently has a usable browser page."""
        ensure = getattr(self.engine, "ensure_page", None)
        if ensure is not None:
            return bool(await ensure())
        # Lightweight test/custom engines predate ensure_page. Preserve their
        # contract while still detecting a Playwright-like closed page.
        page = getattr(self.engine, "page", None)
        if page is None:
            return False
        is_closed = getattr(page, "is_closed", None)
        return not is_closed() if callable(is_closed) else True

    @staticmethod
    def _is_target_closed_error(exc: Exception) -> bool:
        """Recognize Playwright close/disconnect failures across versions."""
        name = type(exc).__name__.lower()
        message = str(exc).lower()
        return (
            "targetclosed" in name
            or "target page, context or browser has been closed" in message
            or "page has been closed" in message
            or "browser has been closed" in message
            or "browser has been disconnected" in message
        )

    def _abort_closed_browser(self, target: str) -> None:
        """Stop queue draining after Chromium/context becomes unrecoverable."""
        if self._abort_crawl:
            return
        self._abort_crawl = True
        reason = "browser/page closed; crawl stopped"
        self._stop_reason = reason
        log.warning("%s at %s", reason, target)
        self.store.log_action(
            ActionLog(
                kind="navigate",
                target=target,
                performed=False,
                reason=reason,
            )
        )

    async def _dismiss_modal_with_escape(self, modal: dict, base_state: str) -> bool:
        """Try the platform-standard Escape dismissal once per modal state."""
        signature = self._modal_state_key(modal, base_state)
        if signature in self._escaped_modals:
            return False
        self._escaped_modals.add(signature)
        try:
            await self.page.keyboard.press("Escape")
            await self.page.wait_for_timeout(50)
            current = await extract_interactions(self.page)
            current_modal = current.get("active_modal")
            # Closing one stacked dialog may immediately expose another. Compare
            # modal identity instead of requiring the page to have no modal at
            # all; otherwise controls from the just-closed surface go stale.
            dismissed = (
                not current_modal
                or self._modal_state_key(current_modal, base_state) != signature
            )
            self.store.log_action(
                ActionLog(
                    kind="dismiss",
                    target=str(modal.get("selector") or "modal"),
                    detail="Escape",
                    performed=dismissed,
                    reason="" if dismissed else "modal remained open",
                )
            )
            return dismissed
        except Exception as exc:
            self.store.log_action(
                ActionLog(
                    kind="dismiss",
                    target=str(modal.get("selector") or "modal"),
                    detail="Escape",
                    performed=False,
                    reason=f"error: {type(exc).__name__}",
                )
            )
            return False

    async def _at_base(self, base_state: str) -> bool:
        """True if the page is still on the base route we are exploring."""
        try:
            is_closed = getattr(self.page, "is_closed", None)
            if callable(is_closed) and is_closed():
                return False
            return self.page.url == base_state or self.page.url.rstrip("/") == base_state.rstrip("/")
        except Exception:
            return False

    async def _restore(self, base_state: str) -> None:
        """Return to the base route after an interaction navigated away."""
        if not await self._ensure_page():
            self._abort_closed_browser(base_state)
            return
        try:
            await self._visit_base(base_state)
        except Exception:
            # last resort: hard reload the base URL
            try:
                await self.engine.goto(base_state)
            except Exception:
                pass

    async def _safe_click(self, selector: str, label: str) -> str:
        """Click one fresh, interactable control and return a typed outcome."""
        await self.rate.acquire()
        try:
            el = await self.page.query_selector(selector)
            if el is None:
                self.store.log_action(
                    ActionLog(
                        kind="click",
                        target=selector,
                        detail=label,
                        performed=False,
                        reason="element missing after DOM refresh",
                    )
                )
                return _CLICK_FAILED
            if not await el.is_visible() or not await el.is_enabled():
                self.store.log_action(
                    ActionLog(
                        kind="click",
                        target=selector,
                        detail=label,
                        performed=False,
                        reason="element is not interactable",
                    )
                )
                return _CLICK_FAILED
            await el.click(timeout=3000)
            await self.engine.wait_settled()
            self.store.log_action(ActionLog(kind="click", target=selector, detail=label))
            return _CLICK_OK
        except Exception as exc:
            self.store.log_action(
                ActionLog(kind="click", target=selector, detail=label,
                          performed=False, reason=f"error: {type(exc).__name__}")
            )
            if self._is_target_closed_error(exc):
                return _CLICK_TARGET_CLOSED
            return _CLICK_FAILED

    def _to_navigable(self, href: str, base_url: str) -> str | None:
        """Decide if a discovered href should be queued, and in what form."""
        if not href:
            return None
        href = href.strip()
        # Hash-router links belong to the configured SPA shell. Resolving them
        # against every server route creates duplicate states such as
        # /server-page#/users and /panel#/users for the same application route.
        resolution_base = self.config.target_url if href.startswith("#") else base_url
        full = urljoin(resolution_base, href)
        parsed = urlparse(full)
        if parsed.scheme not in {"http", "https"}:
            return None
        if not self.engine.scope.in_scope(full):
            return None
        if not self.engine.scope.allowed_by_robots(full):
            return None
        if is_static_asset(full) or has_repeating_segments(parsed.path):
            return None
        return full
