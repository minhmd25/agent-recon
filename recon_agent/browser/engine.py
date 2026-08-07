"""PlaywrightEngine — thin async lifecycle wrapper around Chromium (plan §6).

Owns the browser/context/page, injects the init script before load, wires the
passive collectors, and (optionally) aborts out-of-scope requests with a single
route — this is the one legitimate use of page.route: abort, not observe.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urljoin

from playwright.async_api import async_playwright

from ..config import ReconConfig
from ..safety.scope import ScopeGuard
from ..store.endpoint_store import EndpointStore
from .collectors import NetworkCollector

_INIT_SCRIPT_PATH = Path(__file__).parent / "init_scripts.js"


class PlaywrightEngine:
    def __init__(self, config: ReconConfig, store: EndpointStore, scope: ScopeGuard):
        self.config = config
        self.store = store
        self.scope = scope
        self._pw = None
        self._browser = None
        self._context = None
        self.page = None
        self._last_safe_url: str | None = None
        self.collector = NetworkCollector(
            store,
            scope,
            challenge_url_patterns=config.policy.challenge_url_patterns,
            challenge_status_codes=config.policy.challenge_status_codes,
        )

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.config.headless)
        self._context = await self._browser.new_context(ignore_https_errors=True)

        # Inject history/fetch/XHR/WebSocket hooks BEFORE any page script runs.
        if _INIT_SCRIPT_PATH.exists():
            await self._context.add_init_script(
                path=str(_INIT_SCRIPT_PATH)
            )

        self.collector.attach_context(self._context)

        # Context-level routing also covers popups/new tabs. The robots rules are
        # loaded later but ScopeGuard is consulted dynamically on every request.
        if self.config.scope.enabled or self.config.scope.respect_robots:
            await self._context.route("**/*", self._scope_route)

        self.page = await self._context.new_page()
        self._configure_page(self.page)

    def _configure_page(self, page) -> None:
        """Apply crawler defaults/listeners to a newly adopted browser page."""
        page.set_default_timeout(self.config.nav_timeout_ms)
        self.collector.attach_page(page)

    async def ensure_page(self) -> bool:
        """Keep a usable page when a tab closes; fail if Chromium is gone.

        Popups and user-closed tabs are normal browser events. Reuse another
        open tab when possible, otherwise create a fresh page in the existing
        context. A disconnected browser/context is not recoverable here and is
        reported to the navigator so it can stop instead of draining its queue.
        """
        try:
            if self._browser is None or self._context is None:
                return False
            if not self._browser.is_connected():
                return False
            if self.page is not None and not self.page.is_closed():
                return True
            open_pages = [page for page in self._context.pages if not page.is_closed()]
            self.page = open_pages[-1] if open_pages else await self._context.new_page()
            self._configure_page(self.page)
            return True
        except Exception:
            return False

    async def _scope_route(self, route) -> None:
        """Fail closed for out-of-scope traffic, including document redirects.

        Playwright does not necessarily invoke a route handler again for the
        destination of a server-side redirect. Merely checking ``request.url``
        can therefore allow an in-scope URL such as ``/redirect?to=...`` to load
        a third-party document. Fetch top-level document responses without
        following redirects, inspect ``Location``, then let the browser consume
        the response only when the next hop is allowed.
        """
        request = route.request
        url = request.url
        allowed = self.scope.in_scope(url) and self.scope.allowed_by_robots(url)
        if not allowed:
            await self._abort_route(route)
            return

        if request.is_navigation_request() and request.resource_type == "document":
            try:
                response = await route.fetch(max_redirects=0)
            except Exception:
                # A failed policy preflight is not a reason to bypass policy.
                await self._abort_route(route)
                return

            if response.status in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if location:
                    destination = urljoin(url, location)
                    if (
                        not self.scope.in_scope(destination)
                        or not self.scope.allowed_by_robots(destination)
                    ):
                        await self._abort_route(route)
                        return
            try:
                await route.fulfill(response=response)
            except Exception:
                await self._abort_route(route)
            return

        try:
            await route.continue_()
        except Exception:
            # A route can already be cancelled/handled during page teardown.
            # Never turn that race into a fail-open request.
            return

    @staticmethod
    async def _abort_route(route) -> None:
        try:
            await route.abort()
        except Exception:
            # Already-handled routes need no fallback. In particular, calling
            # continue_() here would make a scope failure fail open.
            pass

    async def goto(self, url: str):
        """Navigate and wait for the network to settle."""
        if not self.scope.in_scope(url) or not self.scope.allowed_by_robots(url):
            raise RuntimeError(f"navigation target is outside scope: {url}")
        try:
            await self.page.goto(url, wait_until="domcontentloaded")
        except Exception:
            # An aborted redirect can leave Chromium in a transient navigation
            # teardown even when page.url still shows the previous URL. Restore
            # the last settled in-scope state before the crawler consumes its
            # next queued hash route.
            await self._recover_last_safe_page()
            raise
        await self.wait_settled()
        final_url = self.page.url
        if (
            not self.scope.in_scope(final_url)
            or not self.scope.allowed_by_robots(final_url)
        ):
            await self._recover_last_safe_page()
            raise RuntimeError(f"navigation escaped scope: {final_url}")
        self._last_safe_url = final_url
        return self.page

    async def _recover_last_safe_page(self) -> None:
        safe_url = self._last_safe_url
        if not safe_url or self.page is None or self.page.is_closed():
            return
        for _ in range(2):
            try:
                # Let Chromium finish replacing the failed navigation's
                # execution context before starting the recovery navigation.
                await self.page.wait_for_timeout(100)
                await self.page.goto(safe_url, wait_until="domcontentloaded")
                await self.wait_settled()
                return
            except Exception:
                continue

    async def wait_settled(self) -> None:
        try:
            await self.page.wait_for_load_state(
                "networkidle", timeout=self.config.networkidle_ms
            )
        except Exception:
            # networkidle can time out on long-polling apps; that's fine.
            pass

    async def fetch_text(self, url: str, max_redirects: int = 5) -> str | None:
        """Fetch in-scope text without following an unchecked redirect.

        APIRequestContext requests do not pass through ``page.route``. Redirects
        are therefore followed manually so an in-scope probe cannot escape to a
        third-party host (or a robots-disallowed path) behind a 3xx response.
        """
        current = url
        try:
            for _ in range(max_redirects + 1):
                if not self.scope.in_scope(current):
                    return None
                if not self.scope.allowed_by_robots(current):
                    return None
                resp = await self._context.request.get(current, max_redirects=0)
                if resp.status in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        return None
                    current = urljoin(current, location)
                    continue
                if resp.ok:
                    return await resp.text()
                return None
        except Exception:
            return None
        return None

    async def stop(self) -> None:
        for closer in (self._context, self._browser):
            try:
                if closer:
                    await closer.close()
            except Exception:
                pass
        try:
            if self._pw:
                await self._pw.stop()
        except Exception:
            pass
