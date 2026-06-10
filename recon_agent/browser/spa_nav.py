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

import asyncio
import json
import os
import re
import time
from datetime import UTC, datetime

from ..config import ReconConfig
from ..logsetup import get_logger
from ..safety.guards import is_logout, should_skip_interaction
from ..safety.rate_limit import RateLimiter
from ..store.endpoint_store import EndpointStore
from ..store.models import ActionLog
from .collectors import drain_init_calls, drain_routes
from .dom_extract import extract_interactions, parse_forms

log = get_logger("crawl")

QUEUE_LOG_NAME = "crawl_queue.jsonl"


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
        self._clicked_nav_selectors: set[str] = set()
        self._clicked_content_selectors: set[str] = set()
        # Wall-clock deadline for the whole crawl (set in crawl()); None = no cap.
        self._deadline: float | None = None
        self._queue_log_file = None
        # template_key -> how many concrete variants we've already queued, used to
        # cap query-value/id traps (e.g. ?section=<hundreds of plugins>).
        self._template_counts: dict[str, int] = {}
        self.stop_reason = "not_started"
        self.queue_remaining = 0
        self.seen_count = 0

    @property
    def page(self):
        return self.engine.page

    async def crawl(self, base_url: str, seeds: list[str] | None = None) -> None:
        """Entry point: BFS over routes starting from base_url.

        `seeds` are extra start URLs (e.g. a post-login landing page) queued at
        depth 0 alongside base_url, so an authenticated area is explored even
        when it isn't linked from the public entry point.
        """
        self._open_queue_log()
        try:
            # queue of (path, depth); start with the base route + any seeds.
            queue: list[tuple[str, int]] = []
            seen_targets: set[str] = set()
            pending_keys: set[str] = set()

            self._enqueue_queue_target(queue, pending_keys, base_url, 0, source="base")
            for s in seeds or []:
                if s and s != base_url:
                    self._enqueue_queue_target(queue, pending_keys, s, 0, source="seed")
            self._log_queue_event("init", queue, seen_targets=seen_targets)

            # Wall-clock budget for the whole crawl phase. This is the backstop that
            # guarantees termination on a large real app where per-page interaction
            # would otherwise run effectively forever.
            max_seconds = self.config.budget.max_seconds
            self._deadline = (time.monotonic() + max_seconds) if max_seconds else None

            while queue and self._pages_visited < self.config.budget.max_pages:
                if self._deadline is not None and time.monotonic() >= self._deadline:
                    self.stop_reason = "global_time_budget"
                    self.queue_remaining = len(queue)
                    self.seen_count = len(seen_targets)
                    log.info("crawl: global time budget reached (%.0fs) — stopping with "
                             "%d pages visited, %d queued", max_seconds,
                             self._pages_visited, len(queue))
                    self._log_queue_event(
                        "budget_stop",
                        queue,
                        seen_targets=seen_targets,
                        reason="global_time_budget",
                        max_seconds=max_seconds,
                    )
                    break
                target, depth = queue.pop(0)
                pending_keys.discard(self._target_key(target))
                self._log_queue_event(
                    "dequeue",
                    queue,
                    seen_targets=seen_targets,
                    target=target,
                    depth=depth,
                )
                if depth > self.config.budget.max_depth:
                    self._log_queue_event(
                        "skip_depth",
                        queue,
                        seen_targets=seen_targets,
                        target=target,
                        depth=depth,
                        max_depth=self.config.budget.max_depth,
                    )
                    continue
                target_key = self._target_key(target)
                if target_key in seen_targets:
                    self._log_queue_event(
                        "skip_seen",
                        queue,
                        seen_targets=seen_targets,
                        target=target,
                        depth=depth,
                        target_key=target_key,
                    )
                    continue
                seen_targets.add(target_key)

                await self.rate.acquire()
                log.info("→ visit %s  (depth %d, %d/%d pages)", target, depth,
                         self._pages_visited + 1, self.config.budget.max_pages)
                self._log_queue_event(
                    "visit_start",
                    queue,
                    seen_targets=seen_targets,
                    target=target,
                    depth=depth,
                    target_key=target_key,
                )
                # Snapshot the API set so endpoints fired during this visit can be
                # attributed back to the route (route → triggers → endpoint edge).
                api_before = self.store.api_keys()
                await self._visit_base(target)
                self._pages_visited += 1

                # the actual settled URL is our base state for restore comparisons
                base_state = self.page.url

                # harvest forms + clickables at this route
                try:
                    new_routes = await self._explore_current(base_state, depth)
                except BaseException as exc:
                    self._log_queue_event(
                        "explore_error",
                        queue,
                        seen_targets=seen_targets,
                        target=target,
                        depth=depth,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    raise
                # Record the route → endpoint edge for any endpoints discovered
                # while exploring this route (no-op for non-route targets).
                self.store.record_triggers_for_path(
                    target, self.store.api_keys() - api_before
                )
                self._log_queue_event(
                    "visit_done",
                    queue,
                    seen_targets=seen_targets,
                    target=target,
                    depth=depth,
                    base_state=base_state,
                    discovered_count=len(new_routes),
                )
                for r in new_routes:
                    href, route_meta = self._route_href_and_meta(r)
                    source = route_meta.pop("source", "discovered")
                    full, skip_reason = self._navigation_candidate(
                        href, base_url, route_meta
                    )
                    if not full:
                        self._log_queue_event(
                            "enqueue_skip_invalid",
                            queue,
                            seen_targets=seen_targets,
                            href=href,
                            source=source,
                            reason=skip_reason,
                            **route_meta,
                        )
                        continue
                    target_key = self._target_key(full)
                    if target_key in seen_targets:
                        self._log_queue_event(
                            "enqueue_skip_seen",
                            queue,
                            seen_targets=seen_targets,
                            target=full,
                            depth=depth + 1,
                            target_key=target_key,
                            source=source,
                            href=href,
                            **route_meta,
                        )
                        continue
                    if target_key in pending_keys:
                        self._log_queue_event(
                            "enqueue_skip_pending",
                            queue,
                            seen_targets=seen_targets,
                            target=full,
                            depth=depth + 1,
                            target_key=target_key,
                            source=source,
                            href=href,
                            **route_meta,
                        )
                        continue
                    # Per-template cap: once we've queued enough concrete variants
                    # of one template (e.g. ?section=<plugin>), treat the rest as
                    # redundant — this is the trap defense that keeps the queue
                    # bounded without losing genuinely distinct routes.
                    template_key = self._template_key(full)
                    cap = self.config.budget.max_variants_per_template
                    if cap and self._template_counts.get(template_key, 0) >= cap:
                        self._log_queue_event(
                            "enqueue_skip_template_cap",
                            queue,
                            seen_targets=seen_targets,
                            target=full,
                            depth=depth + 1,
                            target_key=target_key,
                            template_key=template_key,
                            cap=cap,
                            source=source,
                            href=href,
                            **route_meta,
                        )
                        continue
                    self._template_counts[template_key] = (
                        self._template_counts.get(template_key, 0) + 1
                    )
                    self._enqueue_queue_target(
                        queue,
                        pending_keys,
                        full,
                        depth + 1,
                        source=source,
                        href=href,
                        seen_targets=seen_targets,
                        **route_meta,
                    )

            if self.stop_reason == "not_started":
                if not queue:
                    self.stop_reason = "queue_empty"
                elif self._pages_visited >= self.config.budget.max_pages:
                    self.stop_reason = "max_pages"
                else:
                    self.stop_reason = "page_budget"
            self.queue_remaining = len(queue)
            self.seen_count = len(seen_targets)
            self._log_queue_event(
                "done",
                queue,
                seen_targets=seen_targets,
                reason=self.stop_reason,
            )
        finally:
            self._close_queue_log()

    @property
    def queue_log_path(self) -> str:
        return os.path.join(self.config.output_dir, QUEUE_LOG_NAME)

    def summary(self) -> dict:
        """Crawl coverage metadata for reports and operator status."""
        return {
            "crawl_status": "complete" if self.stop_reason == "queue_empty" else "partial",
            "crawl_stop_reason": self.stop_reason,
            "pages_visited": self._pages_visited,
            "queue_remaining": self.queue_remaining,
            "seen_count": self.seen_count,
            "max_pages": self.config.budget.max_pages,
            "max_depth": self.config.budget.max_depth,
            "max_seconds": self.config.budget.max_seconds,
        }

    def _open_queue_log(self) -> None:
        if self._queue_log_file is not None:
            return
        os.makedirs(self.config.output_dir, exist_ok=True)
        self._queue_log_file = open(self.queue_log_path, "a", encoding="utf-8", buffering=1)

    def _close_queue_log(self) -> None:
        if self._queue_log_file is None:
            return
        try:
            self._queue_log_file.close()
        finally:
            self._queue_log_file = None

    def _enqueue_queue_target(
        self,
        queue: list[tuple[str, int]],
        pending_keys: set[str],
        target: str,
        depth: int,
        *,
        source: str,
        seen_targets: set[str] | None = None,
        **extra,
    ) -> None:
        queue.append((target, depth))
        pending_keys.add(self._target_key(target))
        self._log_queue_event(
            "enqueue",
            queue,
            seen_targets=seen_targets or set(),
            target=target,
            depth=depth,
            source=source,
            target_key=self._target_key(target),
            **extra,
        )

    def _log_queue_event(
        self,
        event: str,
        queue: list[tuple[str, int]],
        *,
        seen_targets: set[str],
        **fields,
    ) -> None:
        if self._queue_log_file is None:
            return
        pending_preview = [
            {"target": target, "depth": depth}
            for target, depth in queue[:20]
        ]
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "event": event,
            "queue_size": len(queue),
            "seen_count": len(seen_targets),
            "pages_visited": self._pages_visited,
            "pending_preview": pending_preview,
            **fields,
        }
        try:
            self._queue_log_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._queue_log_file.flush()
        except Exception:
            log.debug("could not write crawl queue event", exc_info=True)

    @staticmethod
    def _target_key(target: str) -> str:
        """Exact-dedup key: have we already queued *this concrete URL*?

        Templates variable PATH segments (pure-digit/uuid/date/hash ids) so a row
        listing like /user/2/edit, /user/5/edit ... collapses, but KEEPS query
        values so distinct query variants (?section=a vs ?section=b) remain
        separate and can be sampled. The per-template cap (see `_template_key`)
        bounds how many such variants we actually visit.
        """
        from urllib.parse import urlparse

        from ..store.normalize import normalize_url, template_path

        if not target:
            return ""
        parsed = urlparse(target)
        if target.startswith("#"):
            frag = target[1:]
        elif parsed.fragment:
            frag = parsed.fragment
        else:
            # Non-hash URL: template the path, keep the query verbatim.
            return normalize_url(target, drop_query_values=False).rstrip("/")

        frag_path = frag.split("?", 1)[0]
        tmpl = template_path(frag_path if frag_path.startswith("/") else "/" + frag_path)
        rest = frag[len(frag_path):]  # preserve ?query verbatim on hash routes
        return "#" + (tmpl if tmpl.startswith("/") else "/" + tmpl) + rest

    @staticmethod
    def _template_key(target: str) -> str:
        """Grouping key: which *template* does this URL belong to?

        Drops query VALUES (keeps keys) on top of path templating, so every
        /admin/settings.php?section=<plugin> shares one template key. The crawler
        visits at most `max_variants_per_template` concrete variants per template,
        which is what stops query-value traps (hundreds of sections, thousands of
        ids) from dominating the queue.
        """
        from urllib.parse import parse_qsl, urlencode, urlparse

        from ..store.normalize import normalize_url, template_path

        if not target:
            return ""
        if target.startswith("#") or urlparse(target).fragment:
            frag = target[1:] if target.startswith("#") else urlparse(target).fragment
            path = frag.split("?", 1)[0]
            tmpl = template_path(path if path.startswith("/") else "/" + path)
            keys = sorted({k for k, _ in parse_qsl(
                frag.split("?", 1)[1] if "?" in frag else "", keep_blank_values=True)})
            q = "?" + urlencode([(k, "") for k in keys]) if keys else ""
            return "#" + (tmpl if tmpl.startswith("/") else "/" + tmpl) + q
        return normalize_url(target, drop_query_values=True).rstrip("/")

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

    async def _explore_current(self, base_state: str, depth: int) -> list[object]:
        """Extract interactions at the current state, click safe clickables, diff.

        `base_state` is the route we are exploring; any interaction that navigates
        away (a form submit, a link-like button) is followed by a restore to this
        state, so (a) the landed API URL is not mis-recorded as a UI route and
        (b) the next interaction operates on the correct page, not a stale one.
        """
        await self._dismiss_blocking_overlays()
        raw = await extract_interactions(self.page)

        # Per-page budgets: a dense page (dozens of widgets) must not starve the
        # rest of the crawl. Bound both wall-clock and interaction count, and
        # respect the global deadline.
        per_page = self.config.budget.max_seconds_per_page
        page_deadline = (time.monotonic() + per_page) if per_page else None
        max_interactions = self.config.budget.max_interactions_per_page
        interactions = 0

        def _page_budget_left() -> bool:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                return False
            if page_deadline is not None and time.monotonic() >= page_deadline:
                return False
            return interactions < max_interactions

        # 1. drain SPA route changes + init-script calls BEFORE any interaction,
        #    so we attribute them to this clean base state.
        await drain_init_calls(self.page, self.store, self.engine.scope)
        discovered: list[object] = [
            {"href": route, "source": "route"} for route in await drain_routes(self.page, self.store)
        ]

        # 2. links -> route queue (deterministic, no click needed)
        for link in sorted(raw.get("links", []), key=self._link_priority):
            href = link.get("href")
            if href:
                discovered.append(
                    {
                        "href": href,
                        "source": "link",
                        "link_text": link.get("text") or "",
                        "selector": link.get("selector") or "",
                        "location": link.get("location") or "",
                        "visible": bool(link.get("visible", True)),
                        "attrs": self._queue_attrs(link.get("attrs") or {}),
                    }
                )

        # 3. forms -> store + Phase-3 hook. A submit may navigate away (e.g. a GET
        #    search form), so restore base afterwards.
        for form in parse_forms(raw, action_base=self.page.url):
            stored = self.store.add_form(form)
            if self.on_form is not None:
                if not _page_budget_left():
                    log.debug("page budget reached — skipping remaining forms")
                    break
                interactions += 1
                await self._bounded(
                    self._handle_form_interaction(stored, base_state),
                    label=f"form {form.action}",
                    deadline=page_deadline,
                )

        # 4. click buttons/role=button to reveal hidden endpoints (aggressive),
        #    skipping logout always and destructive in safe-mode.
        for btn in raw.get("buttons", []):
            if not _page_budget_left():
                log.debug("page budget reached (%ss / %d interactions) — "
                          "skipping remaining buttons", per_page or 0, max_interactions)
                break
            text = (btn.get("text") or "") + " " + (btn.get("aria") or "")
            selector = btn.get("selector")
            location = (btn.get("location") or "content").lower()
            if not selector:
                continue
            # Nav-button dedup must survive per-render id churn: Moodle (and many
            # SPAs) regenerate element ids on every page load (#drop-down-<hash>,
            # #action-menu-toggle-N), so a raw-selector set re-clicks the same
            # global widget (notification bell, message drawer, user menu) on
            # every page — each click costs a nav + restore, often a timeout.
            # Key nav widgets by their STABLE identity (label + normalized
            # selector) so each is clicked once for the whole crawl.
            click_key = self._click_dedup_key(btn)
            if location == "nav":
                # A nav toggle with no label/aria is page chrome (a menu opener),
                # not an endpoint-revealing control — skip it outright.
                if not text.strip():
                    self.store.log_action(
                        ActionLog(kind="click", target=selector, detail="",
                                  performed=False, reason="nav chrome (no label)")
                    )
                    continue
                if click_key in self._clicked_nav_selectors:
                    continue
            elif click_key in self._clicked_content_selectors:
                continue
            guard_text = " ".join([text, selector, str(btn.get("attrs") or "")])
            skip, reason = should_skip_interaction(guard_text, self.config.safety.safe_mode)
            if skip:
                self.store.log_action(
                    ActionLog(kind="click", target=selector, detail=text.strip(),
                              performed=False, reason=reason)
                )
                continue
            if location == "nav":
                self._clicked_nav_selectors.add(click_key)
            else:
                self._clicked_content_selectors.add(click_key)
            interactions += 1
            await self._bounded(
                self._click_interaction(selector, text.strip(), base_state, discovered),
                label=f"click {selector}",
                deadline=page_deadline,
            )

        return discovered

    async def _handle_form_interaction(self, stored, base_state: str) -> None:
        """One form interaction: run the hook, then restore base if it navigated."""
        await self.on_form(stored)
        if not await self._at_base(base_state):
            await self._restore(base_state)

    async def _click_interaction(
        self, selector: str, label: str, base_state: str, discovered: list[object]
    ) -> None:
        """One click interaction: click, collect, then restore/close transient UI."""
        await self._safe_click(selector, label)
        # a click may push a route or fire calls — collect, then restore.
        await drain_init_calls(self.page, self.store, self.engine.scope)
        discovered.extend(
            {"href": route, "source": "click_route"}
            for route in await drain_routes(self.page, self.store)
        )
        if not await self._at_base(base_state):
            await self._restore(base_state)
        else:
            await self._click_visible_options(base_state, discovered)
            await self._close_transient_ui()

    async def _bounded(self, coro, label: str, deadline: float | None = None) -> None:
        """Run one interaction under a hard timeout so it cannot blow the budget.

        The per-page/global deadlines are only checked *between* interactions; a
        single slow navigation could otherwise stall indefinitely. Wrapping each
        interaction in a timeout is what actually keeps the budget honest. When a
        page `deadline` is given, the interaction timeout is clamped to the time
        left on the page so one dense page (dozens of Moodle admin widgets) can't
        overrun its budget and starve the rest of the crawl. On timeout we log and
        try to bring the page back to a usable base state.
        """
        limit = self.config.budget.max_seconds_per_interaction
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            limit = min(limit, remaining) if limit else remaining
        if not limit:
            await coro
            return
        try:
            await asyncio.wait_for(coro, timeout=limit)
        except TimeoutError:
            # asyncio.wait_for raises asyncio.TimeoutError, which IS the builtin
            # TimeoutError on Python 3.11+ (the project's floor).
            log.debug("interaction exceeded %ss budget, skipping: %s", limit, label)
            self.store.log_action(
                ActionLog(kind="click", target=label, detail="",
                          performed=False, reason="interaction timeout")
            )

    async def _click_visible_options(self, base_state: str, discovered: list[object]) -> None:
        """Click transient dropdown/list options opened by the previous click.

        Many SPA dropdowns render options into a global overlay after clicking a
        combobox/mat-select. These options are not present in the original DOM
        snapshot, so do a tiny second pass before closing transient UI.
        """
        try:
            options = await self.page.evaluate(_VISIBLE_OPTIONS_JS)
        except Exception:
            return
        for option in (options or [])[:5]:
            selector = option.get("selector") or ""
            label = option.get("label") or ""
            if not selector:
                continue
            skip, reason = should_skip_interaction(label, self.config.safety.safe_mode)
            if skip:
                self.store.log_action(
                    ActionLog(kind="click", target=selector, detail=label,
                              performed=False, reason=reason)
                )
                continue
            await self._safe_click(selector, label)
            await drain_init_calls(self.page, self.store, self.engine.scope)
            discovered.extend(
                {"href": route, "source": "click_route"}
                for route in await drain_routes(self.page, self.store)
            )
            if not await self._at_base(base_state):
                await self._restore(base_state)
                return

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

    @staticmethod
    def _route_href_and_meta(route: object) -> tuple[str, dict]:
        if isinstance(route, dict):
            href = str(route.get("href") or "")
            meta = {
                k: v
                for k, v in route.items()
                if k != "href" and v not in (None, "", {}, [])
            }
            return href, meta
        return str(route or ""), {}

    @staticmethod
    def _queue_attrs(attrs: dict) -> dict:
        keep = ("id", "class", "title", "aria-label", "role")
        return {k: str(attrs[k])[:200] for k in keep if attrs.get(k)}

    # Per-render id churn: Moodle/YUI mint fresh ids every page load, e.g.
    # `drop-down-6a2809e7af8426a2809e778be817`, `action-menu-toggle-3`,
    # `yui_3_18_1_1_...`. Collapse the volatile tail so the same logical control
    # maps to one stable key across pages.
    _VOLATILE_ID_RE = re.compile(
        r"("
        r"-?[0-9a-f]{12,}"           # long hex blobs (the dominant Moodle pattern)
        r"|yui_[0-9_]+"             # YUI auto ids
        r"|-\d+(?=$|[\s>.:#\[])"     # trailing numeric suffixes like -3, -1
        r")",
        re.IGNORECASE,
    )

    @classmethod
    def _normalize_selector(cls, selector: str) -> str:
        """Strip per-render volatile ids so the same control keys consistently."""
        if not selector:
            return ""
        return cls._VOLATILE_ID_RE.sub("#", selector)

    @classmethod
    def _click_dedup_key(cls, btn: dict) -> str:
        """Stable identity for a clickable, robust to per-render id churn.

        Prefer the human-facing label (text+aria) since global widgets keep their
        label even as ids change; fall back to a selector with volatile ids
        normalized away. Location is folded in so an identically-labelled nav vs
        content control stay distinct.
        """
        text = " ".join(
            (str(btn.get("text") or "") + " " + str(btn.get("aria") or "")).split()
        ).lower()
        location = str(btn.get("location") or "content").lower()
        if text:
            return f"{location}|label:{text}"
        return f"{location}|sel:{cls._normalize_selector(str(btn.get('selector') or ''))}"

    @staticmethod
    def _link_priority(link: dict) -> tuple[int, int, str]:
        href = str(link.get("href") or "").lower()
        text = str(link.get("text") or "").lower()
        location = str(link.get("location") or "")
        location_rank = {
            "sidebar": 0,
            "nav": 1,
            "content": 2,
            "chrome": 3,
        }.get(location, 2)
        noise = 0
        if (
            href in {"", "#"}
            or (href.startswith("#") and not href.startswith(("#/", "#!")))
            or "logout" in href
            or "switchrole" in href
            or "sesskey=" in href
            or "lang=" in href
            or "logout" in text
        ):
            noise = 1
        return (noise, location_rank, href)

    def _navigation_candidate(
        self, href: str, base_url: str, metadata: dict | None = None
    ) -> tuple[str | None, str]:
        """Normalize a discovered href, and explain why non-routes are skipped."""
        from urllib.parse import urljoin, urlparse, urlunparse

        href = (href or "").strip()
        if not href:
            return None, "empty_href"

        parsed_href = urlparse(href)
        if parsed_href.scheme and parsed_href.scheme not in {"http", "https"}:
            return None, "unsupported_scheme"

        if href.startswith("#"):
            # Only real SPA hash routes are navigable. Page anchors like
            # #maincontent/#sb-1/#contacts-tab-panel just churn the queue.
            if href.startswith(("#/", "#!")):
                return href, ""
            return None, "hash_anchor"

        if href.startswith(("http://", "https://")):
            full = href
        else:
            full = urljoin(base_url, href)

        if not self.engine.scope.in_scope(full):
            return None, "out_of_scope"

        parsed = urlparse(full)
        if parsed.fragment and not parsed.fragment.startswith(("/", "!")):
            full = urlunparse(parsed._replace(fragment=""))
            parsed = urlparse(full)

        skip_reason = self._navigation_skip_reason(full, metadata or {})
        if skip_reason:
            return None, skip_reason
        return full, ""

    def _to_navigable(self, href: str, base_url: str) -> str | None:
        """Decide if a discovered href should be queued, and in what form."""
        full, _ = self._navigation_candidate(href, base_url)
        return full

    @staticmethod
    def _navigation_skip_reason(full: str, metadata: dict) -> str:
        from urllib.parse import parse_qsl, urlparse

        parsed = urlparse(full)
        path = parsed.path.lower()
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        query_keys = {k.lower() for k, _ in query_pairs}
        haystack = " ".join(
            [
                full,
                str(metadata.get("link_text") or ""),
                str(metadata.get("selector") or ""),
                str(metadata.get("attrs") or ""),
            ]
        ).lower()

        if is_logout(haystack) or "/login/logout" in path or path.endswith("/logout.php"):
            return "logout"
        if "switchrole" in path or "switchrole" in haystack:
            return "switchrole"
        if "customizer.php" in path:
            return "theme_customizer"
        if "lang" in query_keys:
            return "language_toggle"
        if "sesskey" in query_keys:
            return "session_action"
        if any(k.startswith("bui_") for k in query_keys):
            return "dashboard_edit_action"
        state_changing_keys = {
            "adminedit",
            "delete",
            "deleteid",
            "deleteall",
            "remove",
            "removeid",
            "hide",
            "hideid",
            "show",
            "showid",
            "move",
            "moveid",
            "editid",
            "confirm",
            "confirmdelete",
        }
        if query_keys & state_changing_keys:
            return "state_changing_query"
        path_tail = path.rsplit("/", 1)[-1]
        if any(word in path_tail for word in ("delete", "remove", "destroy")):
            return "state_changing_path"
        return ""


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


_VISIBLE_OPTIONS_JS = r"""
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
        const siblings = Array.prototype.filter.call(parent.children, (c) => c.tagName === node.tagName);
        if (siblings.length > 1) part += ":nth-of-type(" + (siblings.indexOf(node) + 1) + ")";
      }
      parts.unshift(part);
      node = parent;
    }
    return parts.join(" > ");
  };
  const selector = "mat-option, [role=option], mat-list-option, [role=menuitem]";
  return Array.from(document.querySelectorAll(selector))
    .filter(visible)
    .map((el) => ({
      selector: generateSelector(el),
      label: (el.innerText || el.textContent || el.getAttribute("aria-label") || "")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 200)
    }))
    .filter((item) => item.selector && item.label);
}
"""
