"""PlaywrightEngine — thin async lifecycle wrapper around Chromium (plan §6).

Owns the browser/context/page, injects the init script before load, wires the
passive collectors, and (optionally) aborts out-of-scope requests with a single
route — this is the one legitimate use of page.route: abort, not observe.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from ..config import ReconConfig
from ..logsetup import get_logger
from ..safety.scope import ScopeGuard
from ..store.endpoint_store import EndpointStore
from .collectors import NetworkCollector

_INIT_SCRIPT_PATH = Path(__file__).parent / "init_scripts.js"

log = get_logger(__name__)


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
        # True once a persisted auth session (storage_state) was loaded at start,
        # so auth.perform_login can try to reuse it instead of logging in again.
        self.storage_state_loaded = False

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.config.headless)
        context_kwargs: dict = {"ignore_https_errors": True}
        # Resume from a persisted authenticated session when one exists.
        ss_path = self.config.auth.storage_state_path
        if ss_path and Path(ss_path).exists():
            context_kwargs["storage_state"] = ss_path
            self.storage_state_loaded = True
            log.info("engine: loading saved storage_state from %s", ss_path)
        self._context = await self._browser.new_context(**context_kwargs)

        # Inject history/fetch/XHR/WebSocket hooks BEFORE any page script runs.
        if _INIT_SCRIPT_PATH.exists():
            await self._context.add_init_script(
                path=str(_INIT_SCRIPT_PATH)
            )

        self.page = await self._new_page()

    async def _new_page(self):
        page = await self._context.new_page()
        page.set_default_timeout(self.config.nav_timeout_ms)
        self.collector.attach(page)

        # Abort out-of-scope requests to keep results clean (route used correctly:
        # to abort, not to observe). Only when scope is enabled.
        if self.config.scope.enabled:
            await page.route("**/*", self._scope_route)
        return page

    async def reset_page(self) -> None:
        """Replace a page that got stuck in a failed/interrupted navigation."""
        old_page = self.page
        try:
            if old_page and not old_page.is_closed():
                await old_page.close()
        except Exception:
            pass
        self.page = await self._new_page()

    async def _scope_route(self, route) -> None:
        url = route.request.url
        if self.scope.in_scope(url):
            await route.continue_()
        else:
            try:
                await route.abort()
            except Exception:
                await route.continue_()

    async def goto(self, url: str, *, retries: int = 1):
        """Navigate and wait for the network to settle.

        Real login flows sometimes leave Playwright in a transient state where a
        follow-up goto races with a still-running redirect and fails with
        "interrupted by another navigation to chrome-error://chromewebdata/".
        One page reset + retry is cheap and keeps the crawl from dying on that
        recoverable browser state.
        """
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                await self.page.goto(url, wait_until="domcontentloaded")
                await self.wait_settled()
                return self.page
            except PlaywrightError as exc:
                last_error = exc
                if attempt >= retries:
                    break
                log.warning("navigation failed, retrying with a fresh page: %s",
                            _short_error(exc))
                await self._recover_page_after_navigation_error()
        if last_error is not None:
            raise last_error
        return self.page

    async def _recover_page_after_navigation_error(self) -> None:
        try:
            await self.page.wait_for_load_state("domcontentloaded", timeout=1000)
        except Exception:
            pass
        await asyncio.sleep(0.25)
        await self.reset_page()

    async def wait_settled(self) -> None:
        try:
            await self.page.wait_for_load_state(
                "networkidle", timeout=self.config.networkidle_ms
            )
        except Exception:
            # networkidle can time out on long-polling apps; that's fine.
            pass

    async def save_storage_state(self, path: str) -> None:
        """Persist cookies + localStorage so a later run can skip login."""
        parent = Path(path).parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        await self._context.storage_state(path=path)

    async def fetch_text(self, url: str) -> str | None:
        """Fetch a resource as text via the page context (for robots/JS bundles)."""
        try:
            resp = await self._context.request.get(url)
            if resp.ok:
                return await resp.text()
        except Exception:
            return None
        return None

    async def fetch_meta(self, url: str) -> dict | None:
        """Fetch a URL and return {status, headers} (for the Target Profile)."""
        try:
            resp = await self._context.request.get(url)
            return {"status": resp.status, "headers": dict(resp.headers)}
        except Exception:
            return None

    async def cookies(self) -> list[dict]:
        """Current context cookies (name/secure/httpOnly/sameSite for the profile)."""
        try:
            return await self._context.cookies()
        except Exception:
            return []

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


def _short_error(exc: Exception) -> str:
    """Compact Playwright's multiline call log for one-line progress logging."""
    first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return first[:240]
