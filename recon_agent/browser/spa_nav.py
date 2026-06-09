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

from ..config import ReconConfig
from ..logsetup import get_logger
from ..safety.guards import should_skip_interaction
from ..safety.rate_limit import RateLimiter
from ..store.endpoint_store import EndpointStore
from ..store.models import ActionLog
from .collectors import drain_init_calls, drain_routes
from .dom_extract import extract_interactions, parse_forms

log = get_logger("crawl")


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
        self._clicked_selectors: set[str] = set()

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
            if target in seen_targets:
                continue
            seen_targets.add(target)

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
                full = self._to_navigable(r, base_url)
                if full and full not in seen_targets:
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
        from urllib.parse import urlparse

        if url.startswith(("http://", "https://")):
            parsed = urlparse(url)
            if parsed.fragment:
                shell = f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"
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
        await self._dismiss_blocking_overlays()
        raw = await extract_interactions(self.page)

        # 1. drain SPA route changes + init-script calls BEFORE any interaction,
        #    so we attribute them to this clean base state.
        await drain_init_calls(self.page, self.store, self.engine.scope)
        discovered: list[str] = list(await drain_routes(self.page, self.store))

        # 2. links -> route queue (deterministic, no click needed)
        for link in raw.get("links", []):
            href = link.get("href")
            if href:
                discovered.append(href)

        # 3. forms -> store + Phase-3 hook. A submit may navigate away (e.g. a GET
        #    search form), so restore base afterwards.
        for form in parse_forms(raw, action_base=self.page.url):
            stored = self.store.add_form(form)
            if self.on_form is not None:
                await self.on_form(stored)
                if not await self._at_base(base_state):
                    await self._restore(base_state)

        # 4. click buttons/role=button to reveal hidden endpoints (aggressive),
        #    skipping logout always and destructive in safe-mode.
        for btn in raw.get("buttons", []):
            text = (btn.get("text") or "") + " " + (btn.get("aria") or "")
            selector = btn.get("selector")
            if not selector or selector in self._clicked_selectors:
                continue
            skip, reason = should_skip_interaction(text, self.config.safety.safe_mode)
            if skip:
                self.store.log_action(
                    ActionLog(kind="click", target=selector, detail=text.strip(),
                              performed=False, reason=reason)
                )
                continue
            self._clicked_selectors.add(selector)
            await self._safe_click(selector, text.strip())
            # a click may push a route or fire calls — collect, then restore.
            await drain_init_calls(self.page, self.store, self.engine.scope)
            discovered.extend(await drain_routes(self.page, self.store))
            if not await self._at_base(base_state):
                await self._restore(base_state)
            else:
                await self._close_transient_ui()

        return discovered

    async def _dismiss_blocking_overlays(self) -> None:
        """Dismiss cookie banners, welcome dialogs, and similar blocking UI.

        These controls are not recon actions; they are page chrome that can sit
        above the real app and make every later click time out. Keep this narrow:
        only visible controls inside overlay-like containers are considered, and
        only labels that clearly mean dismiss/accept/close are clicked.
        """
        attempted: set[tuple[str, str]] = set()
        for _ in range(6):
            candidate = await self._find_overlay_dismiss_candidate()
            if not candidate:
                return
            selector = candidate.get("selector") or ""
            label = candidate.get("label") or ""
            if not selector:
                return
            key = (selector, label)
            if key in attempted:
                return
            attempted.add(key)
            skip, reason = should_skip_interaction(label, self.config.safety.safe_mode)
            if skip:
                self.store.log_action(
                    ActionLog(kind="click", target=selector, detail=label,
                              performed=False, reason=reason)
                )
                return
            ok = await self._click_overlay_control(selector, label)
            if not ok:
                return
            await drain_init_calls(self.page, self.store, self.engine.scope)
            await drain_routes(self.page, self.store)

    async def _find_overlay_dismiss_candidate(self) -> dict | None:
        try:
            return await self.page.evaluate(_OVERLAY_DISMISS_JS)
        except Exception:
            return None

    async def _click_overlay_control(self, selector: str, label: str) -> bool:
        await self.rate.acquire()
        try:
            locator = self.page.locator(selector).first
            await locator.click(timeout=1500)
            await self._wait_overlay_control_hidden(selector)
            await self.engine.wait_settled()
            self.store.log_action(
                ActionLog(kind="click", target=selector, detail=label)
            )
            log.info("dismiss overlay: %s", label or selector)
            return True
        except Exception:
            # Some overlay libraries animate or cover their own controls; a DOM
            # click is acceptable here because this is just clearing page chrome.
            try:
                clicked = await self.page.evaluate(
                    "(sel) => { const el = document.querySelector(sel); "
                    "if (!el) return false; el.click(); return true; }",
                    selector,
                )
                if clicked:
                    await self._wait_overlay_control_hidden(selector)
                    await self.engine.wait_settled()
                    self.store.log_action(
                        ActionLog(kind="click", target=selector, detail=label)
                    )
                    log.info("dismiss overlay: %s", label or selector)
                    return True
            except Exception:
                pass
            self.store.log_action(
                ActionLog(kind="click", target=selector, detail=label,
                          performed=False, reason="overlay dismiss failed")
            )
            return False

    async def _wait_overlay_control_hidden(self, selector: str) -> None:
        try:
            await self.page.locator(selector).first.wait_for(state="hidden", timeout=1000)
        except Exception:
            try:
                await self.page.wait_for_timeout(150)
            except Exception:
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

    async def _close_transient_ui(self) -> None:
        """Close menus, drawers, dialogs, and tooltips that did not change URL."""
        for _ in range(2):
            try:
                await self.page.keyboard.press("Escape")
                await self.page.wait_for_timeout(100)
            except Exception:
                break
        await self._dismiss_blocking_overlays()

    async def _safe_click(self, selector: str, label: str) -> None:
        """Click a selector, tolerate failure, record the action."""
        await self.rate.acquire()
        try:
            el = await self.page.query_selector(selector)
            if el is None:
                return
            if not await el.is_visible():
                self.store.log_action(
                    ActionLog(kind="click", target=selector, detail=label,
                              performed=False, reason="hidden")
                )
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
        from urllib.parse import urlparse

        if not href:
            return None
        # in-scope only
        if href.startswith(("http://", "https://")):
            if not self.engine.scope.in_scope(href):
                return None
            return href
        if href.startswith("#"):
            # hash route -> navigate live as a path
            return href
        if href.startswith("/"):
            base = urlparse(base_url)
            return f"{base.scheme}://{base.netloc}{href}"
        return None


_OVERLAY_DISMISS_JS = r"""
() => {
  const cssEscape = (s) =>
    (window.CSS && CSS.escape) ? CSS.escape(s) : String(s).replace(/([^\w-])/g, "\\$1");

  const visible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || style.display === "none" || Number(style.opacity) === 0) {
      return false;
    }
    const box = el.getBoundingClientRect();
    return box.width > 0 && box.height > 0;
  };

  const clickableAtCenter = (el) => {
    const box = el.getBoundingClientRect();
    const x = Math.min(Math.max(box.left + box.width / 2, 0), window.innerWidth - 1);
    const y = Math.min(Math.max(box.top + box.height / 2, 0), window.innerHeight - 1);
    const top = document.elementFromPoint(x, y);
    return top === el || (top && el.contains(top));
  };

  const generateSelector = (el) => {
    if (!el || el.nodeType !== 1) return "";
    if (el.id) return "#" + cssEscape(el.id);
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node !== document.body) {
      let part = node.tagName.toLowerCase();
      if (node.id) {
        parts.unshift("#" + cssEscape(node.id));
        break;
      }
      const parent = node.parentNode;
      if (parent) {
        const siblings = Array.prototype.filter.call(
          parent.children,
          (c) => c.tagName === node.tagName
        );
        if (siblings.length > 1) {
          part += ":nth-of-type(" + (siblings.indexOf(node) + 1) + ")";
        }
      }
      parts.unshift(part);
      node = parent;
    }
    return parts.join(" > ");
  };

  const overlayGroups = [
    [
      "[role=dialog]",
      "[aria-modal=true]",
      ".mat-mdc-dialog-container",
      ".mat-dialog-container",
      ".modal",
      ".dialog"
    ].join(","),
    [
      ".cc-window",
      ".cookie",
      ".mat-mdc-snack-bar-container",
      ".snackbar",
      ".toast",
      ".cdk-overlay-container"
    ].join(",")
  ];

  const controlSelector = [
    "button",
    "a[role=button]",
    "a[aria-label]",
    "[role=button]",
    "input[type=button]",
    "input[type=submit]"
  ].join(",");

  const positive = /(dismiss|close|accept|agree|got it|okay|ok\b|continue|skip|not now|no thanks|allow|chấp nhận|đồng ý|đóng|bỏ qua|tôi hiểu|me want it)/i;
  const negative = /(learn|more|info|help|details|privacy|terms|policy|settings|preferences|wait)/i;
  for (const overlaySelector of overlayGroups) {
    const overlays = Array.from(document.querySelectorAll(overlaySelector)).filter(visible);
    for (const overlay of overlays) {
      const controls = Array.from(overlay.querySelectorAll(controlSelector))
        .filter((el) => visible(el) && clickableAtCenter(el));
      for (const el of controls) {
        const label = [
          el.innerText || el.textContent || "",
          el.getAttribute("aria-label") || "",
          el.getAttribute("title") || "",
          el.getAttribute("value") || ""
        ].join(" ").replace(/\s+/g, " ").trim();
        if (!label || !positive.test(label)) continue;
        if (negative.test(label) && !/(dismiss|close|accept|agree|ok\b|me want it|chấp nhận|đồng ý|đóng)/i.test(label)) {
          continue;
        }
        return { selector: generateSelector(el), label };
      }
    }
  }
  return null;
}
"""
