"""Virtual form extraction for SPA/framework controls without native <form>."""

from __future__ import annotations

import pytest
from playwright.async_api import async_playwright

from recon_agent.browser.dom_extract import extract_interactions, parse_forms
from recon_agent.orchestrator import ReconOrchestrator
from recon_agent.safety.rate_limit import RateLimiter
from recon_agent.store.endpoint_store import EndpointStore


class _Engine:
    def __init__(self, page):
        self.page = page

    async def wait_settled(self) -> None:
        await self.page.wait_for_timeout(50)


@pytest.mark.asyncio
async def test_extracts_virtual_spa_form_and_ignores_nav_button():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.set_content(
            """
            <header>
              <button id="search-open" type="button">search</button>
            </header>
            <mat-paginator>
              <mat-select id="pageSize" role="combobox">Items per page: 15</mat-select>
              <button id="nextPage" type="button">Next page</button>
            </mat-paginator>
            <main>
              <section id="login-panel">
                <label for="emailControl">Email</label>
                <input id="emailControl" required />
                <label for="passwordControl">Password</label>
                <input id="passwordControl" type="password" required />
                <button id="loginButton" type="submit" disabled>Log in</button>
              </section>
            </main>
            """
        )

        raw = await extract_interactions(page)
        forms = parse_forms(raw, action_base="http://example.test/#/login")

        assert len(forms) == 1
        form = forms[0]
        assert form.method == "post"
        assert form.ui_selector == "#login-panel"
        assert form.submit_selector == "#loginButton"
        assert [f["id"] for f in form.fields] == ["emailControl", "passwordControl"]

        await browser.close()


@pytest.mark.asyncio
async def test_link_extraction_includes_selector_and_shell_location():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.set_content(
            """
            <aside class="fixed-sidebar-left">
              <a id="calendar-menu" href="/calendar/view.php?view=month">Lịch</a>
            </aside>
            <header>
              <a id="profile-link" href="/user/profile.php?id=2">Profile</a>
            </header>
            <main>
              <a id="content-link" href="/course/index.php">Course</a>
            </main>
            """
        )

        raw = await extract_interactions(page)
        by_id = {link["attrs"]["id"]: link for link in raw["links"]}

        assert by_id["calendar-menu"]["selector"] == "#calendar-menu"
        assert by_id["calendar-menu"]["location"] == "sidebar"
        assert by_id["profile-link"]["location"] == "chrome"
        assert by_id["content-link"]["location"] == "content"

        await browser.close()


@pytest.mark.asyncio
async def test_submit_virtual_form_fills_by_field_id_and_selector():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.set_content(
            """
            <section id="login-panel">
              <input id="emailControl" />
              <input id="passwordControl" type="password" />
              <div id="questionSelect" role="combobox"
                   onclick="document.querySelector('#panel').hidden = false">Question</div>
              <div id="panel" hidden>
                <div role="option"
                     onclick="window.selectedQuestion = 'first'; panel.hidden = true">
                  First question
                </div>
              </div>
              <textarea placeholder="Comment"></textarea>
              <button id="loginButton" type="submit" disabled
                      onclick="window.submitted = [
                        document.querySelector('#emailControl').value,
                        document.querySelector('#passwordControl').value,
                        document.querySelector('textarea').value,
                        window.selectedQuestion || ''
                      ]">
                Log in
              </button>
            </section>
            <script>
              const update = () => {
                loginButton.disabled = !(
                  emailControl.value && passwordControl.value &&
                  document.querySelector('textarea').value
                );
              };
              emailControl.addEventListener('input', update);
              passwordControl.addEventListener('input', update);
              document.querySelector('textarea').addEventListener('input', update);
            </script>
            """
        )

        raw = await extract_interactions(page)
        form = parse_forms(raw)[0]
        comment_key = form.fields[3]["selector"]
        orch = object.__new__(ReconOrchestrator)
        orch.engine = _Engine(page)
        orch.rate = RateLimiter(None)
        orch.store = EndpointStore()

        await orch._submit_form(
            form,
            {
                "emailControl": "test@example.com",
                "passwordControl": "Passw0rd!23",
                "questionSelect": "",
                comment_key: "hello",
            },
        )

        assert form.submitted is True
        assert await page.evaluate("() => window.submitted") == [
            "test@example.com",
            "Passw0rd!23",
            "hello",
            "first",
        ]

        await browser.close()
