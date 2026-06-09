"""E2E tests for authenticated recon against the fixture server.

Valid creds: alice / s3cret. The protected page /dashboard-secret and
/api/v1/secret/* return 401 without the session cookie, 200 with it — so a
successful login is observable in what the crawl discovers.
"""

import pytest
from playwright.async_api import Error as PlaywrightError

from recon_agent.browser.auth import _submit_login_form
from recon_agent.config import AuthConfig, LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator
from tests.fixtures.server import FixtureServer


def _base_config(server, tmp_path):
    config = ReconConfig(target_url=server.base_url, output_dir=str(tmp_path))
    config.llm = LLMConfig(enabled=False)
    config.headless = True
    config.budget.max_pages = 30
    config.networkidle_ms = 1200
    return config


@pytest.mark.asyncio
async def test_login_success_unlocks_protected(tmp_path):
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        config.auth = AuthConfig(
            enabled=True,
            username="alice",
            password="s3cret",
            login_url=server.base_url + "/login",
        )
        orch = ReconOrchestrator(config)
        result = await orch.run()

    assert orch.authenticated is True, "login should have succeeded"
    assert result["meta"]["authenticated"] is True
    assert result["meta"]["auth_user"] == "alice"

    # protected resources are reachable only with the session — their presence
    # (with 200, not 401) proves the authenticated crawl saw more.
    templates = {e["url_template"]: e for e in result["export"]["api_endpoints"]}
    secret = [t for t in templates if "/secret/" in t or "dashboard-secret" in t]
    assert secret, f"expected protected resources after login: {list(templates)}"

    # the post-login landing page was seeded into the crawl, so the secret API
    # behind it (/api/v1/secret/data) is discovered with a 200 — not just the
    # login-redirect page.
    secret_api = [
        e for t, e in templates.items()
        if "/api/v1/secret/" in t and 200 in e["status_codes"]
    ]
    assert secret_api, (
        "expected /api/v1/secret/* discovered with 200 via the seeded landing page"
    )


@pytest.mark.asyncio
async def test_login_failure_is_reported(tmp_path):
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        config.auth = AuthConfig(
            enabled=True,
            username="alice",
            password="WRONG",
            login_url=server.base_url + "/login",
            failure_text="Invalid credentials",
        )
        # perform_login raises LoginError on failure_text; the orchestrator
        # catches it and continues unauthenticated. Assert via the result.
        orch = ReconOrchestrator(config)
        result = await orch.run()

    assert orch.authenticated is False
    assert result["meta"]["authenticated"] is False


@pytest.mark.asyncio
async def test_no_auth_means_no_protected(tmp_path):
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        # auth disabled (default)
        result = await ReconOrchestrator(config).run()

    # without login, secret API returns 401; the secret dashboard page is never
    # discovered as a 200 resource.
    eps = {e["url_template"]: e for e in result["export"]["api_endpoints"]}
    for tmpl, e in eps.items():
        if "/api/v1/secret/" in tmpl:
            assert 200 not in e["status_codes"], "secret API should be 401 when anon"


@pytest.mark.asyncio
async def test_login_submit_navigation_context_destroyed_counts_as_submitted():
    class _Button:
        async def click(self):
            raise PlaywrightError(
                "Execution context was destroyed, most likely because of a navigation"
            )

    class _Page:
        pressed = False

        async def query_selector(self, selector):
            assert selector == "button[type='submit']"
            return _Button()

        async def press(self, selector, key):
            self.pressed = True

    page = _Page()
    assert await _submit_login_form(page, "input[type='password']") is True
    assert page.pressed is False
