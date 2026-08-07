"""Browser engine routing setup contracts."""

import pytest

import recon_agent.browser.engine as engine_module
from recon_agent.browser.engine import PlaywrightEngine
from recon_agent.config import ReconConfig
from recon_agent.safety.scope import ScopeGuard
from recon_agent.store.endpoint_store import EndpointStore


class _Page:
    def __init__(self):
        self.closed = False

    def set_default_timeout(self, timeout):
        self.timeout = timeout

    def on(self, event, callback):
        pass

    def is_closed(self):
        return self.closed


class _FailedNavigationPage(_Page):
    def __init__(self, safe_url):
        super().__init__()
        self.url = safe_url
        self.safe_url = safe_url
        self.goto_calls = []

    async def goto(self, url, **kwargs):
        self.goto_calls.append(url)
        if url != self.safe_url:
            self.url = "chrome-error://chromewebdata/"
            raise RuntimeError("blocked navigation")
        self.url = self.safe_url

    async def wait_for_timeout(self, milliseconds):
        assert milliseconds == 100

    async def wait_for_load_state(self, *args, **kwargs):
        pass


class _Request:
    def __init__(self, url, *, navigation=False, resource_type="xhr"):
        self.url = url
        self._navigation = navigation
        self.resource_type = resource_type

    def is_navigation_request(self):
        return self._navigation


class _Response:
    def __init__(self, status=200, headers=None):
        self.status = status
        self.headers = headers or {}


class _Route:
    def __init__(self, request, response=None, *, abort_error=False):
        self.request = request
        self.response = response or _Response()
        self.abort_error = abort_error
        self.calls = []

    async def fetch(self, **kwargs):
        self.calls.append(("fetch", kwargs))
        return self.response

    async def fulfill(self, **kwargs):
        self.calls.append(("fulfill", kwargs))

    async def continue_(self):
        self.calls.append(("continue", {}))

    async def abort(self):
        self.calls.append(("abort", {}))
        if self.abort_error:
            raise RuntimeError("route already handled")


class _Context:
    def __init__(self):
        self.pages = []
        self.routes = []

    async def add_init_script(self, path):
        pass

    def on(self, event, callback):
        pass

    async def route(self, pattern, callback):
        self.routes.append((pattern, callback))

    async def new_page(self):
        page = _Page()
        self.pages.append(page)
        return page


class _Browser:
    def __init__(self, context):
        self.context = context
        self.connected = True

    async def new_context(self, **kwargs):
        return self.context

    def is_connected(self):
        return self.connected


class _Chromium:
    def __init__(self, browser):
        self.browser = browser

    async def launch(self, **kwargs):
        return self.browser


class _Playwright:
    def __init__(self, context):
        self.chromium = _Chromium(_Browser(context))


class _Starter:
    def __init__(self, playwright):
        self.playwright = playwright

    async def start(self):
        return self.playwright


@pytest.mark.asyncio
async def test_respect_robots_installs_route_even_when_host_scope_is_disabled(monkeypatch):
    config = ReconConfig(target_url="https://example.test/")
    config.scope.enabled = False
    config.scope.respect_robots = True
    context = _Context()
    monkeypatch.setattr(
        engine_module,
        "async_playwright",
        lambda: _Starter(_Playwright(context)),
    )
    engine = PlaywrightEngine(config, EndpointStore(), ScopeGuard(config.scope))

    await engine.start()

    assert len(context.routes) == 1
    assert context.routes[0][0] == "**/*"


@pytest.mark.asyncio
async def test_ensure_page_adopts_open_tab_then_recreates_closed_page(monkeypatch):
    config = ReconConfig(target_url="https://example.test/")
    context = _Context()
    browser = _Browser(context)
    playwright = _Playwright(context)
    playwright.chromium = _Chromium(browser)
    monkeypatch.setattr(
        engine_module,
        "async_playwright",
        lambda: _Starter(playwright),
    )
    engine = PlaywrightEngine(config, EndpointStore(), ScopeGuard(config.scope))
    await engine.start()

    original = engine.page
    popup = _Page()
    context.pages.append(popup)
    original.closed = True

    assert await engine.ensure_page() is True
    assert engine.page is popup
    assert popup.timeout == config.nav_timeout_ms

    popup.closed = True
    assert await engine.ensure_page() is True
    assert engine.page not in {original, popup}

    browser.connected = False
    engine.page.closed = True
    assert await engine.ensure_page() is False


@pytest.mark.asyncio
async def test_scope_route_blocks_cross_origin_document_redirect():
    config = ReconConfig(target_url="https://example.test/").finalize()
    engine = PlaywrightEngine(config, EndpointStore(), ScopeGuard(config.scope))
    route = _Route(
        _Request(
            "https://example.test/redirect",
            navigation=True,
            resource_type="document",
        ),
        _Response(302, {"location": "https://outside.test/page"}),
    )

    await engine._scope_route(route)

    assert [name for name, _ in route.calls] == ["fetch", "abort"]


@pytest.mark.asyncio
async def test_scope_abort_failure_never_fails_open():
    config = ReconConfig(target_url="https://example.test/").finalize()
    engine = PlaywrightEngine(config, EndpointStore(), ScopeGuard(config.scope))
    route = _Route(
        _Request("https://outside.test/script.js"),
        abort_error=True,
    )

    await engine._scope_route(route)

    assert [name for name, _ in route.calls] == ["abort"]


@pytest.mark.asyncio
async def test_failed_navigation_restores_last_safe_page_before_reraising():
    safe_url = "https://example.test/#/"
    config = ReconConfig(target_url=safe_url).finalize()
    engine = PlaywrightEngine(config, EndpointStore(), ScopeGuard(config.scope))
    engine.page = _FailedNavigationPage(safe_url)
    engine._last_safe_url = safe_url

    with pytest.raises(RuntimeError, match="blocked navigation"):
        await engine.goto("https://example.test/redirect")

    assert engine.page.goto_calls == ["https://example.test/redirect", safe_url]
    assert engine.page.url == safe_url
