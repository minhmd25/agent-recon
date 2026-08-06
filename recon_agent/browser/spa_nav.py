"""SPA navigation engine (plan §6.4) — the hard core of the crawl.

A SPA changes app state in-place; you cannot just goto() each link. So we BFS
from a known base state:

  1. Return to base state (reload the base route, wait for settle).
  2. Snapshot the clickable elements (via dom_extract) and the route baseline.
  3. For each unvisited clickable (filtered by the logout/destructive guard):
        click -> wait for settle -> diff new API calls & routes -> record.
  4. Restore: history.back()/reload base; hard-reload if state is lost.
  5. Newly discovered routes are queued (normalized & deduped by the store).

Budget (max_pages/max_depth) makes this converge. Wizards/modals with deep state
are flagged for the LLM (UC4, v1.1); we do not click blindly.
"""

from __future__ import annotations

from urllib.parse import urljoin, urlparse

from ..config import ReconConfig
from ..logsetup import get_logger
from ..safety.guards import should_skip_interaction
from ..safety.rate_limit import RateLimiter
from ..store.endpoint_store import EndpointStore
from ..store.models import ActionLog
from ..store.normalize import has_repeating_segments, is_static_asset
from .collectors import drain_init_calls, drain_routes
from .dom_extract import extract_interactions, parse_forms

log = get_logger("crawl")

_MAX_STATE_ROUNDS = 3
_MAX_SCROLL_PASSES = 2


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
        self._pages_visited = 0
        self._clicked_interactions: set[str] = set()

    @property
    def page(self):
        return self.engine.page

    async def crawl(self, base_url: str, seeds: list[str] | None = None) -> None:
        """Entry point: BFS over routes starting from base_url.

        `seeds` are extra start URLs (e.g. a post-login landing page) queued at
        depth 0 alongside base_url, so an authenticated area is explored even
        when it isn't linked from the public entry point.
        """
        # queue of (path, depth); start with the base route + any seeds.
        queue: list[tuple[str, int]] = [(base_url, 0)]
        for s in seeds or []:
            if s and s != base_url:
                queue.append((s, 0))
        seen_targets: set[str] = set()

        while queue and self._pages_visited < self.config.budget.max_pages:
            target, depth = queue.pop(0)
            if depth > self.config.budget.max_depth:
                continue
            target_key = self.store.crawl_key(target)
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            if not self.engine.scope.in_scope(target):
                continue
            if not self.engine.scope.allowed_by_robots(target):
                continue

            await self.rate.acquire()
            log.info("→ visit %s  (depth %d, %d/%d pages)", target, depth,
                     self._pages_visited + 1, self.config.budget.max_pages)
            await self._visit_base(target)
            self._pages_visited += 1

            # the actual settled URL is our base state for restore comparisons
            base_state = self.page.url

            # harvest forms + clickables at this route
            new_routes = await self._explore_current(base_state, depth)
            for r in new_routes:
                full = self._to_navigable(r, base_state)
                if full and self.store.crawl_key(full) not in seen_targets:
                    queue.append((full, depth + 1))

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
        await self._reveal_lazy_content()
        raw = await extract_interactions(self.page)
        discovered: list[str] = []

        # A small fixed-point loop catches controls/forms revealed by a modal or
        # accordion click without building a full UI-state graph. Stop as soon as
        # the distilled DOM shape is stable, with a hard cap for animated apps.
        for _ in range(_MAX_STATE_ROUNDS):
            await drain_init_calls(self.page, self.store, self.engine.scope)
            discovered.extend(await drain_routes(self.page, self.store))

            for candidate in raw.get("api_endpoints", []):
                full = urljoin(self.page.url, str(candidate))
                if self.engine.scope.in_scope(full) and self.engine.scope.allowed_by_robots(full):
                    self.store.add_api("GET", full, source="dom_attr")

            for link in raw.get("links", []):
                href = link.get("href")
                if href:
                    discovered.append(href)

            # A submit may navigate away (e.g. a GET search form), so restore the
            # route before processing the remaining controls from this snapshot.
            for form in parse_forms(raw, action_base=self.page.url):
                stored = self.store.add_form(form)
                if self.on_form is not None:
                    await self.on_form(stored, base_state)
                    if not await self._at_base(base_state):
                        await self._restore(base_state)

            for btn in raw.get("buttons", []):
                text = (btn.get("text") or "") + " " + (btn.get("aria") or "")
                selector = btn.get("selector")
                # Forms were handled immediately above. Clicking their submit
                # control again would duplicate mutations.
                if btn.get("submits_form"):
                    continue
                if not selector:
                    continue
                # Header/nav controls are normally shared by every route; content
                # controls are keyed by route so the same local ID can reveal
                # different APIs on different screens.
                interaction_key = (
                    selector
                    if btn.get("global_control")
                    else f"{self.store.crawl_key(base_state)}::{selector}"
                )
                if interaction_key in self._clicked_interactions:
                    continue
                self._clicked_interactions.add(interaction_key)
                skip, reason = should_skip_interaction(text, self.config.safety.safe_mode)
                if skip:
                    self.store.log_action(
                        ActionLog(kind="click", target=selector, detail=text.strip(),
                                  performed=False, reason=reason)
                    )
                    continue
                await self._safe_click(selector, text.strip())
                await drain_init_calls(self.page, self.store, self.engine.scope)
                discovered.extend(await drain_routes(self.page, self.store))
                if not await self._at_base(base_state):
                    await self._restore(base_state)

            next_raw = await extract_interactions(self.page)
            if next_raw == raw:
                break
            raw = next_raw

        return discovered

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

    async def _at_base(self, base_state: str) -> bool:
        """True if the page is still on the base route we are exploring."""
        try:
            return self.page.url == base_state or self.page.url.rstrip("/") == base_state.rstrip("/")
        except Exception:
            return False

    async def _restore(self, base_state: str) -> None:
        """Return to the base route after an interaction navigated away."""
        try:
            await self._visit_base(base_state)
        except Exception:
            # last resort: hard reload the base URL
            try:
                await self.engine.goto(base_state)
            except Exception:
                pass

    async def _safe_click(self, selector: str, label: str) -> None:
        """Click a selector, tolerate failure, record the action."""
        await self.rate.acquire()
        try:
            el = await self.page.query_selector(selector)
            if el is None:
                return
            await el.click(timeout=3000)
            await self.engine.wait_settled()
            self.store.log_action(ActionLog(kind="click", target=selector, detail=label))
        except Exception as exc:
            self.store.log_action(
                ActionLog(kind="click", target=selector, detail=label,
                          performed=False, reason=f"error: {type(exc).__name__}")
            )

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
