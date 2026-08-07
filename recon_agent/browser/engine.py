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
        url = route.request.url
        if self.scope.in_scope(url) and self.scope.allowed_by_robots(url):
            await route.continue_()
        else:
            try:
                await route.abort()
            except Exception:
                await route.continue_()

    async def goto(self, url: str):
        """Navigate and wait for the network to settle."""
        await self.page.goto(url, wait_until="domcontentloaded")
        await self.wait_settled()
        return self.page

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
