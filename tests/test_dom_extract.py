"""Live-browser contracts for generic interactability and modal detection."""

import pytest
from playwright.async_api import async_playwright

from recon_agent.browser.dom_extract import extract_interactions, parse_forms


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


@pytest.mark.asyncio
async def test_extracts_constrained_id_only_and_synthetic_form_controls():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.set_content(
                """
                <form id="native" action="/api/profile" method="post">
                  <label for="code">Invite code</label>
                  <input id="code" required pattern="[A-Z]{3}-[0-9]{4}"
                         minlength="8" maxlength="8" autocomplete="one-time-code">
                  <select name="role" required>
                    <option value="" disabled selected>Choose</option>
                    <option value="reader">Reader</option>
                  </select>
                  <button type="submit">Save</button>
                </form>
                <input form="native" name="outside" type="email">
                <section id="react-surface">
                  <div id="nickname" role="textbox" contenteditable="true"></div>
                  <button type="button" data-action="continue">Continue</button>
                </section>
                """
            )

            raw = await extract_interactions(page)
            forms = parse_forms(raw, "https://example.test/settings")

            native = next(form for form in forms if form.ui_selector == "#native")
            code = next(field for field in native.fields if field["id"] == "code")
            assert native.action == "https://example.test/api/profile"
            assert native.synthetic is False
            assert code["selector"] == "#code"
            assert code["type"] == "text"
            assert code["label"] == "Invite code"
            assert code["pattern"] == "[A-Z]{3}-[0-9]{4}"
            assert code["minlength"] == "8"
            assert any(field["name"] == "outside" for field in native.fields)
            role = next(field for field in native.fields if field["name"] == "role")
            assert role["options"][0]["disabled"] is True

            synthetic = next(form for form in forms if form.ui_selector == "#react-surface")
            assert synthetic.synthetic is True
            assert synthetic.method == "unknown"
            assert synthetic.fields[0]["selector"] == "#nickname"
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_distant_unrelated_button_is_not_used_as_synthetic_submit():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.set_content(
                """
                <main id="large-widget">
                  <div><div><div><input id="filter" placeholder="Filter"></div></div></div>
                  <button type="button">Unrelated chart action</button>
                </main>
                """
            )
            raw = await extract_interactions(page)
            synthetic = [item for item in raw["forms"] if item["synthetic"]]
            assert len(synthetic) == 1
            assert synthetic[0]["selector"] == "#filter"
            assert synthetic[0]["submit_selector"] == ""
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_native_form_prefers_explicit_submit_over_earlier_social_button():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.set_content(
                """
                <form id="auth">
                  <button id="social" type="button" role="button">Social</button>
                  <input name="email" type="email">
                  <button id="email-submit" type="submit">Continue</button>
                </form>
                """
            )
            raw = await extract_interactions(page)
            form = next(item for item in raw["forms"] if item["selector"] == "#auth")
            assert form["submit_selector"] == "#email-submit"
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_button_combobox_joins_existing_synthetic_form_but_not_standalone():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.set_content(
                """
                <section id="prompt-form">
                  <textarea id="prompt"></textarea>
                  <button id="model" type="button" role="combobox"
                          aria-controls="models" aria-expanded="false">Model</button>
                  <button id="run" type="button" data-action="run">Run</button>
                </section>
                <section id="chart-only">
                  <button id="chart" type="button" role="combobox"
                          aria-expanded="false">Metric</button>
                </section>
                """
            )
            raw = await extract_interactions(page)
            form = next(item for item in raw["forms"] if item["selector"] == "#prompt-form")
            fields = {field["selector"]: field for field in form["fields"]}
            assert fields["#model"]["type"] == "combobox"
            assert fields["#model"]["aria_controls"] == "models"
            assert not any(item["selector"] == "#chart-only" for item in raw["forms"])
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_disclosure_button_before_field_is_not_a_submit_action():
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            await page.set_content(
                """
                <section id="editor">
                  <button type="button">Optional details</button>
                  <textarea id="description"></textarea>
                </section>
                """
            )
            raw = await extract_interactions(page)
            synthetic = [item for item in raw["forms"] if item["synthetic"]]
            assert len(synthetic) == 1
            assert synthetic[0]["selector"] == "#description"
            assert synthetic[0]["submit_selector"] == ""
        finally:
            await browser.close()
