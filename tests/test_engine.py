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
