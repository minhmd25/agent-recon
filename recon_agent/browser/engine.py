"""PlaywrightEngine — thin async lifecycle wrapper around Chromium (plan §6).

Owns the browser/context/page, injects the init script before load, wires the
passive collectors, and (optionally) aborts out-of-scope requests with a single
route — this is the one legitimate use of page.route: abort, not observe.
"""

from __future__ import annotations

from pathlib import Path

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
        self.collector = NetworkCollector(store, scope)

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.config.headless)
        self._context = await self._browser.new_context(ignore_https_errors=True)

        # Inject history/fetch/XHR/WebSocket hooks BEFORE any page script runs.
        if _INIT_SCRIPT_PATH.exists():
            await self._context.add_init_script(
                path=str(_INIT_SCRIPT_PATH)
            )

        self.page = await self._context.new_page()
        self.page.set_default_timeout(self.config.nav_timeout_ms)
        self.collector.attach(self.page)

        # Abort out-of-scope requests to keep results clean (route used correctly:
        # to abort, not to observe). Only when scope is enabled.
        if self.config.scope.enabled:
            await self.page.route("**/*", self._scope_route)

    async def _scope_route(self, route) -> None:
        url = route.request.url
        if self.scope.in_scope(url):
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

    async def fetch_text(self, url: str) -> str | None:
        """Fetch a resource as text via the page context (for robots/JS bundles)."""
        try:
            resp = await self._context.request.get(url)
            if resp.ok:
                return await resp.text()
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
