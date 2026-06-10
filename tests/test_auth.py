"""E2E tests for authenticated recon against the fixture server.

Valid creds: alice / s3cret. The protected page /dashboard-secret and
/api/v1/secret/* return 401 without the session cookie, 200 with it — so a
successful login is observable in what the crawl discovers.
"""

import pytest
from playwright.async_api import Error as PlaywrightError

from recon_agent.browser.auth import (
    _detect_login_blocker,
    _is_trivial_login,
    _submit_login_form,
    perform_login,
)
from recon_agent.browser.engine import PlaywrightEngine
from recon_agent.config import AuthConfig, LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator
from recon_agent.safety.scope import ScopeGuard
from recon_agent.store.endpoint_store import EndpointStore
from tests.fixtures.server import FixtureServer


def _base_config(server, tmp_path):
    config = ReconConfig(target_url=server.base_url, output_dir=str(tmp_path))
    config.llm = LLMConfig(enabled=False)
    config.headless = True
    config.budget.max_pages = 30
    config.networkidle_ms = 1200
    return config


class _FakePlanClient:
    """Offline LLM stand-in that returns a canned login plan (or blocked signal)."""

    enabled = True

    def __init__(self, result: dict):
        self._result = result
        self.calls = 0

    async def complete_json(self, system, user, schema, label=""):
        self.calls += 1
        return self._result


class _SequencePlanClient:
    """Offline LLM stand-in that returns a different plan per call (multi-step)."""

    enabled = True

    def __init__(self, results: list[dict]):
        self._results = results
        self.calls = 0

    async def complete_json(self, system, user, schema, label=""):
        idx = min(self.calls, len(self._results) - 1)
        self.calls += 1
        return self._results[idx]


async def _login_via_engine(config, auth, client):
    """Run perform_login against a real engine, return (ok, landing_url)."""
    # Mirror the orchestrator: the engine reads config.auth (for storage_state),
    # and perform_login is handed that same auth object.
    config.auth = auth
    config = config.finalize()
    store = EndpointStore(max_distinct_per_segment=config.budget.max_distinct_per_segment)
    scope = ScopeGuard(config.scope)
    engine = PlaywrightEngine(config, store, scope)
    await engine.start()
    try:
        ok = await perform_login(engine, auth, client)
        return ok, engine.page.url
    finally:
        await engine.stop()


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


# --- agent-driven login --------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_login_handles_tenant_select(tmp_path):
    """A required tenant <select> breaks the deterministic path; the agent plan
    sets it and the login succeeds (server only grants the session for acme)."""
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        auth = AuthConfig(
            enabled=True,
            username="alice",
            password="s3cret",
            login_url=server.base_url + "/login-tenant",
            extra_fields={"tenant": "acme"},
        )
        client = _FakePlanClient(
            {
                "actions": [
                    {"action": "fill", "selector": "[name='username']", "value": "alice"},
                    {"action": "fill", "selector": "[name='password']", "value": "s3cret"},
                    {"action": "select", "selector": "select[name='tenant']", "value": "acme"},
                    {"action": "click", "selector": "#loginform button[type='submit']"},
                ]
            }
        )
        ok, landing = await _login_via_engine(config, auth, client)

    assert ok is True, "agent login with tenant select should succeed"
    assert client.calls >= 1, "the planner should have been consulted"
    assert "dashboard-secret" in landing
    assert server.login_post_count == 1


@pytest.mark.asyncio
async def test_agent_login_handles_two_step_email_then_password(tmp_path):
    """A two-step login (email → Next → password) has no password field on the
    first screen, so the deterministic path can't proceed. The agent plans step 1,
    the DOM is re-read, and the agent plans step 2 — the multi-step loop logs in."""
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        auth = AuthConfig(
            enabled=True,
            username="alice",
            password="s3cret",
            login_url=server.base_url + "/login-2step",
            login_mode="always",
        )
        client = _SequencePlanClient(
            [
                # Step 1: only the email field + Next button exist.
                {"actions": [
                    {"action": "fill", "selector": "[name='username']", "value": "alice"},
                    {"action": "click", "selector": "#loginform button[type='submit']"},
                ]},
                # Step 2 (after the password screen is revealed).
                {"actions": [
                    {"action": "fill", "selector": "[name='password']", "value": "s3cret"},
                    {"action": "click", "selector": "#loginform button[type='submit']"},
                ]},
            ]
        )
        ok, landing = await _login_via_engine(config, auth, client)

    assert ok is True, "two-step agent login should succeed"
    assert client.calls >= 2, "the planner should run once per step"
    assert "dashboard-secret" in landing
    # Two POSTs: the email step then the password step.
    assert server.login_post_count == 2


@pytest.mark.asyncio
async def test_login_mfa_is_detected_and_stopped(tmp_path):
    """An OTP/MFA field is a second factor we can't supply — STOP, do not submit."""
    with FixtureServer() as server:
        config = _base_config(server, tmp_path)
        auth = AuthConfig(
            enabled=True,
            username="alice",
            password="s3cret",
            login_url=server.base_url + "/login-mfa",
        )
        client = _FakePlanClient({"actions": []})
        ok, _ = await _login_via_engine(config, auth, client)

    assert ok is False, "MFA login should be stopped, not attempted"
    assert client.calls == 0, "planner must not run once a blocker is detected"
    assert server.login_post_count == 0, "no login form should have been submitted"


@pytest.mark.asyncio
async def test_storage_state_reuse_skips_login(tmp_path):
    """First run logs in and persists storage_state; the second run reuses it and
    never re-submits the login form."""
    state_path = str(tmp_path / "state.json")
    with FixtureServer() as server:
        auth = AuthConfig(
            enabled=True,
            username="alice",
            password="s3cret",
            login_url=server.base_url + "/login",
            storage_state_path=state_path,
        )
        # Run 1: fresh login (deterministic, no client) → persists state.
        config1 = _base_config(server, tmp_path)
        ok1, _ = await _login_via_engine(config1, auth, None)
        assert ok1 is True
        assert server.login_post_count == 1

        # Run 2: a new engine loads the saved state and should reuse the session.
        config2 = _base_config(server, tmp_path)
        ok2, landing2 = await _login_via_engine(config2, auth, None)

    assert ok2 is True, "stored session should be reused"
    assert server.login_post_count == 1, "reused session must not re-POST the login form"


# --- pure-function helpers (offline) -------------------------------------------


def test_is_trivial_login_distinguishes_simple_vs_complex():
    simple = {"forms": [{"fields": [
        {"type": "text", "name": "user"},
        {"type": "password", "name": "pass"},
    ]}]}
    assert _is_trivial_login(simple, AuthConfig(enabled=True)) is True

    # extra_fields configured → not trivial (agent must map them).
    assert _is_trivial_login(simple, AuthConfig(enabled=True, extra_fields={"tenant": "acme"})) is False

    # a required <select> → not trivial.
    with_select = {"forms": [{"fields": [
        {"type": "text", "name": "user"},
        {"type": "password", "name": "pass"},
        {"tag": "select", "name": "tenant", "required": True},
    ]}]}
    assert _is_trivial_login(with_select, AuthConfig(enabled=True)) is False


def test_detect_login_blocker_flags_mfa_and_captcha():
    mfa = {"forms": [{"fields": [
        {"type": "text", "name": "user"},
        {"type": "password", "name": "pass"},
        {"type": "text", "name": "otp", "placeholder": "verification code"},
    ]}]}
    assert _detect_login_blocker(mfa) is not None

    captcha = {"forms": [{"fields": [
        {"type": "text", "name": "user"},
        {"type": "password", "name": "pass"},
    ]}], "buttons": [{"text": "", "aria": "reCAPTCHA challenge"}]}
    assert _detect_login_blocker(captcha) is not None

    clean = {"forms": [{"fields": [
        {"type": "text", "name": "user"},
        {"type": "password", "name": "pass"},
    ]}], "buttons": [{"text": "Log in"}]}
    assert _detect_login_blocker(clean) is None


@pytest.mark.asyncio
async def test_plan_login_filters_invalid_actions_and_respects_blocked():
    from recon_agent.agent.login_planner import plan_login

    structured = {"forms": [{"fields": [
        {"type": "text", "name": "user", "selector": "#user"},
    ]}], "buttons": [{"text": "Login", "selector": "#go"}]}

    # invalid entries (unknown action, missing selector) are dropped.
    client = _FakePlanClient({"actions": [
        {"action": "fill", "selector": "#user", "value": "alice"},
        {"action": "teleport", "selector": "#x"},      # bad action
        {"action": "click"},                            # missing selector
    ]})
    plan = await plan_login(structured, {"username": "alice"}, client)
    assert [a["action"] for a in plan["actions"]] == ["fill"]
    assert plan["blocked"] is False

    # blocked signal is propagated.
    blocked_client = _FakePlanClient({"actions": [], "blocked": True, "blocked_reason": "captcha"})
    plan2 = await plan_login(structured, {"username": "alice"}, blocked_client)
    assert plan2["blocked"] is True
    assert plan2["blocked_reason"] == "captcha"


@pytest.mark.asyncio
async def test_plan_login_returns_empty_when_disabled():
    from recon_agent.agent.login_planner import plan_login

    class _Disabled:
        enabled = False

        async def complete_json(self, *a, **k):  # pragma: no cover - never called
            raise AssertionError("disabled client must not be called")

    plan = await plan_login({"forms": [{"fields": [{"selector": "#u"}]}]}, {}, _Disabled())
    assert plan == {"actions": [], "blocked": False, "blocked_reason": ""}
