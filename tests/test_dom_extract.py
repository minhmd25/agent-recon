"""Live-browser contracts for generic interactability and modal detection."""

import pytest
from playwright.async_api import async_playwright

from recon_agent.browser.dom_extract import extract_interactions


@pytest.mark.asyncio
async def test_extract_interactions_scopes_semantic_and_visual_modals():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1200, "height": 800})
        try:
            await page.set_content(
                """
                <button id="background">Background</button>
                <button id="hidden" style="display:none">Hidden</button>
                <button id="disabled" disabled>Disabled</button>
                <div style="pointer-events:none">
                  <section id="offer" role="dialog" aria-modal="false"
                           style="pointer-events:auto;position:fixed;z-index:50;inset:20%;background:white">
                    <button id="close" data-close>×</button>
                    <button id="cta">Continue</button>
                  </section>
                </div>
                """
            )
            raw = await extract_interactions(page)
            buttons = {item["selector"]: item for item in raw["buttons"]}

            assert raw["active_modal"]["selector"] == "#offer"
            assert raw["active_modal"]["semantic"] is True
            assert buttons["#close"]["in_active_modal"] is True
            assert buttons["#close"]["is_modal_close"] is True
            assert buttons["#cta"]["in_active_modal"] is True
            assert buttons["#background"]["in_active_modal"] is False
            assert buttons["#hidden"]["visible"] is False
            assert buttons["#disabled"]["enabled"] is False

            # Browser top-layer elements outrank ordinary z-index stacking.
            # Hit testing must select the dialog the user can actually reach.
            await page.set_content(
                """
                <section id="high-z" role="dialog"
                         style="position:fixed;z-index:9999;inset:20%;background:white">
                  <button id="covered">Covered</button>
                </section>
                <div id="top-layer" popover="manual"
                     style="position:fixed;inset:0;margin:0;width:100%;height:100%">
                  <section id="top-dialog" role="dialog"
                           style="position:absolute;inset:25%;background:white">
                    <button id="reachable">Reachable</button>
                  </section>
                </div>
                <script>document.getElementById('top-layer').showPopover()</script>
                """
            )
            raw = await extract_interactions(page)
            assert raw["active_modal"]["selector"] == "#top-dialog"
            buttons = {item["selector"]: item for item in raw["buttons"]}
            assert buttons["#covered"]["enabled"] is False
            assert buttons["#reachable"]["enabled"] is True

            # Custom UI libraries often expose no dialog ARIA role: a fixed
            # backdrop plus centered child surface must still be recognized.
            await page.set_content(
                """
                <style>
                  #overlay { position:fixed;z-index:90;inset:0;background:#0008 }
                  #surface { position:absolute;inset:20%;background:white }
                </style>
                <div id="overlay">
                  <div id="surface"><button id="visual-close" data-close>×</button></div>
                </div>
                """
            )
            raw = await extract_interactions(page)

            assert raw["active_modal"]["selector"] == "#surface"
            assert raw["active_modal"]["semantic"] is False
            assert raw["buttons"][0]["is_modal_close"] is True

            await page.set_content(
                """
                <dialog open aria-modal="true">
                  <form><input type="password"><button id="credential">続行</button></form>
                </dialog>
                <button id="tab" role="tab">概要</button>
                <footer><button id="language">English</button></footer>
                """
            )
            raw = await extract_interactions(page)
            buttons = {item["selector"]: item for item in raw["buttons"]}
            assert buttons["#credential"]["is_auth_action"] is True
            assert buttons["#tab"]["is_navigation_control"] is True
            assert buttons["#language"]["global_control"] is True
            assert raw["auth_surface"] is True
        finally:
            await browser.close()
