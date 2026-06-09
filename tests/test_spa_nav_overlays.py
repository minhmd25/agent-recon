"""Overlay dismissal before SPA click exploration."""

from __future__ import annotations

import pytest
from playwright.async_api import async_playwright

from recon_agent.browser.spa_nav import SpaNavigator
from recon_agent.config import ReconConfig
from recon_agent.safety.rate_limit import RateLimiter
from recon_agent.store.endpoint_store import EndpointStore


class _Scope:
    def in_scope(self, url: str) -> bool:
        return True


class _Engine:
    def __init__(self, page):
        self.page = page
        self.scope = _Scope()

    async def wait_settled(self) -> None:
        await self.page.wait_for_timeout(50)


@pytest.mark.asyncio
async def test_dismisses_dialog_then_cookie_banner(tmp_path):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.set_content(
            """
            <div class="cdk-overlay-container">
              <div role="dialog">
                <button id="welcome-dismiss"
                        onclick="document.querySelector('.cdk-overlay-container').remove()">
                  Dismiss
                </button>
              </div>
            </div>
            <div class="cc-window">
              <a id="learn" role="button" aria-label="learn more about cookies"
                 onclick="window.learnClicked = true">But me wait!</a>
              <a id="cookie-dismiss" role="button" aria-label="dismiss cookie message"
                 onclick="document.querySelector('.cc-window').remove()">
                Me want it!
              </a>
            </div>
            <main><button id="real-action">Real action</button></main>
            """
        )

        store = EndpointStore()
        navigator = SpaNavigator(
            _Engine(page),
            store,
            ReconConfig(target_url="http://example.test", output_dir=str(tmp_path)),
            RateLimiter(None),
        )

        await navigator._dismiss_blocking_overlays()

        assert await page.locator(".cdk-overlay-container").count() == 0
        assert await page.locator(".cc-window").count() == 0
        assert await page.evaluate("() => Boolean(window.learnClicked)") is False
        actions = store.export()["actions"]
        assert [a["detail"] for a in actions] == ["Dismiss", "Me want it! dismiss cookie message"]

        await browser.close()
