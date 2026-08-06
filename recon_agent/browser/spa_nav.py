"""SPA navigation engine (plan §6.4) — the hard core of the crawl.

A SPA changes app state in-place; you cannot just goto() each link. So we BFS
from a known base state:

  1. Return to base state (reload the base route, wait for settle).
  2. Snapshot the clickable elements (via dom_extract) and the route baseline.
  3. For each unvisited clickable (filtered by the logout/destructive guard):
        click -> wait for settle -> diff new API calls & routes -> record.
  4. Restore: history.back()/reload base; hard-reload if state is lost.
  5. Newly discovered routes are queued (normalized & deduped by the store).

Page, interaction, and failure budgets make this converge. Every interaction is
followed by a fresh DOM snapshot so stale controls and overlays cannot create a
click/scroll loop.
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

_MAX_SCROLL_PASSES = 2

_CLICK_OK = "ok"
_CLICK_FAILED = "failed"
_CLICK_TARGET_CLOSED = "target_closed"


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
        self._handled_forms: set[str] = set()
        self._escaped_modals: set[str] = set()
        self._modal_close_attempts: dict[str, int] = {}
        self._abort_crawl = False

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

        while (
            queue
            and not self._abort_crawl
            and self._pages_visited < self.config.budget.max_pages
        ):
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
            if is_static_asset(target):
                log.debug("skip non-page resource: %s", target)
                continue

            if not await self._ensure_page():
                self._abort_closed_browser(target)
                break

            await self.rate.acquire()
            log.info("→ visit %s  (depth %d, %d/%d pages)", target, depth,
                     self._pages_visited + 1, self.config.budget.max_pages)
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
        discovered: list[str] = []

        failure_count = 0
        max_interactions = max(0, self.config.budget.max_interactions_per_page)
        max_failures = max(
            1, self.config.budget.max_consecutive_interaction_failures
        )

        # One interaction per fresh snapshot is the central convergence rule:
        # after a modal, route transition, re-render, or failed click we never
        # continue walking stale ElementHandles from an earlier UI state.
        for _ in range(max_interactions):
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
                full = urljoin(self.page.url, str(candidate))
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
                    await self.on_form(self.store.add_form(form), base_state)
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
                skip, reason = should_skip_interaction(
                    text, self.config.safety.safe_mode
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
                    await drain_init_calls(self.page, self.store, self.engine.scope)
                    discovered.extend(await drain_routes(self.page, self.store))
                    if not await self._at_base(base_state):
                        await self._restore(base_state)

                if failure_count >= max_failures:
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

        return discovered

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

    @staticmethod
    def _link_candidate(link: dict) -> str | None:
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
        return str(href) if href else None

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
            dismissed = not current.get("active_modal")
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
