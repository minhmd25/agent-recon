"""Authenticated recon — log in before crawling (plan §6.2, UC2; KE_HOACH §A).

Login is the single highest-leverage step of an authenticated scan: if it fails,
the whole logged-in surface is invisible. So this module runs two ways and picks
per form:

  - Deterministic fast-path: a trivial username + password + submit form is
    filled and submitted with zero LLM tokens (the legacy behaviour).
  - Agent path: anything harder — a tenant/company `<select>`, extra credential
    fields, or a multi-step (email → Next → password) flow — is handed to
    agent.login_planner, which returns an ordered action plan from the *structured*
    DOM (never raw HTML/screenshot). Playwright executes the plan. The agent is
    also used as a fallback when the deterministic try doesn't confirm a session.

`auth.login_mode` controls this (auto/always/never). MFA/OTP and image CAPTCHAs
are detected and the login is stopped rather than hammered. On success the
Playwright storage_state can be persisted (auth.storage_state_path) so re-runs
skip login entirely.

Verification is deliberately conservative: success = (the password field is gone
AND the URL changed) OR a configured success_text is present; explicit failure if
a configured failure_text appears. We log every step so the operator can see what
happened — login is the part most likely to need a manual tweak.

This runs in Phase 0, before the crawl, so every later request carries the
authenticated session cookies.
"""

from __future__ import annotations

import asyncio

from playwright.async_api import Error as PlaywrightError

from ..agent.client import LLMClient
from ..agent.login_planner import plan_login
from ..config import AuthConfig
from ..logsetup import get_logger
from .dom_extract import extract_interactions

log = get_logger(__name__)

# A login control whose name/label/placeholder/context matches one of these is a
# second factor or challenge we cannot satisfy unattended — detect and STOP
# rather than submit something bogus. Includes common Vietnamese phrasings.
_MFA_HINTS = (
    "otp",
    "mfa",
    "2fa",
    "two-factor",
    "two factor",
    "authenticator",
    "one-time",
    "one time",
    "verification code",
    "verify code",
    "security code",
    "mã xác thực",
    "mã otp",
    "mã xác nhận",
)
_CAPTCHA_HINTS = ("captcha", "recaptcha", "hcaptcha", "g-recaptcha")

# Hard ceiling on a single login interaction (fill/click + its follow-up nav),
# mirroring the budget philosophy of spa_nav: no one step may hang the login.
_LOGIN_ACTION_TIMEOUT_S = 8.0

# Heuristics for locating fields when not explicitly configured.
_PW_SELECTOR = "input[type='password']"
# Username is whatever focusable text-like input precedes the password, by these
# common attributes; tried in order.
_USER_SELECTORS = [
    "input[type='email']",
    "input[name='username']",
    "input[name='user']",
    "input[name='email']",
    "input[name='login']",
    "input[id='username']",
    "input[id='user']",
    "input[id='email']",
    "input[type='text']",
]


class LoginError(Exception):
    """Raised when authentication clearly failed (failure_text matched)."""


def _navigation_in_progress(exc: Exception) -> bool:
    """True when Playwright failed because the submit triggered navigation."""
    if not isinstance(exc, PlaywrightError):
        return False
    text = str(exc).lower()
    return (
        "execution context was destroyed" in text
        or "navigation" in text
        or "target page, context or browser has been closed" in text
    )


async def _first_present(page, selectors: list[str]) -> str | None:
    """Return the first selector that matches a visible element, else None."""
    for sel in selectors:
        try:
            el = await page.query_selector(sel)
            if el and await el.is_visible():
                return sel
        except Exception:
            continue
    return None


async def _detect_fields(page, auth: AuthConfig) -> tuple[str | None, str | None]:
    """Resolve (username_selector, password_selector) for the login form."""
    pw_sel = None
    if auth.password_field:
        pw_sel = f"[name='{auth.password_field}'], #{auth.password_field}"
    else:
        if await page.query_selector(_PW_SELECTOR):
            pw_sel = _PW_SELECTOR

    if auth.username_field:
        user_sel = f"[name='{auth.username_field}'], #{auth.username_field}"
    else:
        user_sel = await _first_present(page, _USER_SELECTORS)

    return user_sel, pw_sel


async def _looks_logged_in(page, auth: AuthConfig, before_url: str) -> bool:
    """Best-effort check that a session was established.

    Prefer configured URL-based checks before DOM queries: on slow apps the page
    may already have redirected while the DOM is still busy, and querying the old
    password input can race with navigation.
    """
    try:
        current_url = page.url
    except Exception:
        current_url = ""

    if auth.success_url_contains and auth.success_url_contains in current_url:
        return True

    moved = bool(current_url) and current_url.split("#")[0] != before_url.split("#")[0]

    # explicit body signals win when configured, but body access is best-effort.
    body = ""
    if auth.failure_text or auth.success_text:
        try:
            body = await page.evaluate("() => document.body ? document.body.innerText : ''") or ""
        except Exception as exc:
            log.debug("login: could not read body during verification (%s)", type(exc).__name__)
            body = ""
    if auth.failure_text and auth.failure_text.lower() in body.lower():
        return False
    if auth.success_text:
        return auth.success_text.lower() in body.lower() or moved

    # Default heuristic: URL changed away from the login page OR the password
    # field is gone. Treat DOM-query failures as inconclusive, not as a failed
    # login, because they commonly happen while navigation is settling.
    if moved:
        return True
    try:
        still_has_pw = await page.query_selector(_PW_SELECTOR) is not None
        return not still_has_pw
    except Exception as exc:
        log.debug("login: password-field check failed during verification (%s)",
                  type(exc).__name__)
        return False


async def _submit_login_form(page, pw_sel: str) -> bool:
    """Submit the current login form.

    Some apps navigate immediately after the first successful click. In that
    case Playwright can raise while its execution context is being destroyed.
    That is still a submitted form, so return True and let the post-submit
    verification decide whether the login really worked.
    """
    for sel in ("button[type='submit']", "input[type='submit']", "button"):
        try:
            btn = await page.query_selector(sel)
        except Exception as exc:
            if _navigation_in_progress(exc):
                return True
            continue
        if not btn:
            continue
        try:
            await btn.click()
            return True
        except Exception as exc:
            if _navigation_in_progress(exc):
                return True
            continue

    try:
        await page.press(pw_sel, "Enter")
        return True
    except Exception as exc:
        return _navigation_in_progress(exc)


def _field_haystack(field: dict) -> str:
    """Lowercased blob of a field's identifying text, for hint matching."""
    return " ".join(
        str(field.get(k, ""))
        for k in ("name", "id", "placeholder", "label", "context", "type", "role")
    ).lower()


def _detect_login_blocker(structured: dict) -> str | None:
    """Return a reason string if the login form needs a factor we cannot supply.

    MFA/OTP and image CAPTCHAs are dead-ends for unattended login — we stop and
    report instead of submitting and tripping lockouts. A *simple* form without
    these is None (proceed).
    """
    fields = []
    for form in structured.get("forms", []) or []:
        fields.extend(form.get("fields", []) or [])
    fields.extend(structured.get("inputs", []) or [])

    for field in fields:
        hay = _field_haystack(field)
        if any(h in hay for h in _MFA_HINTS):
            return f"second factor required ({(field.get('name') or field.get('id') or 'otp')})"
        if any(h in hay for h in _CAPTCHA_HINTS):
            return "CAPTCHA present"

    # CAPTCHA widgets often live in a button/aria label rather than an input.
    button_blob = " ".join(
        str(b.get("text", "")) + " " + str(b.get("aria", ""))
        for b in structured.get("buttons", []) or []
    ).lower()
    if any(h in button_blob for h in _CAPTCHA_HINTS):
        return "CAPTCHA present"
    return None


def _is_trivial_login(structured: dict, auth: AuthConfig) -> bool:
    """True when the deterministic path is enough (no agent needed).

    Trivial = exactly one password input, no required <select>/dropdown, and no
    extra credential fields to map. Anything else (tenant picker, multi-field,
    multi-step) is the agent's job.
    """
    if auth.extra_fields:
        return False

    fields = []
    for form in structured.get("forms", []) or []:
        fields.extend(form.get("fields", []) or [])
    if not fields:
        fields = list(structured.get("inputs", []) or [])

    pw_count = sum(1 for f in fields if str(f.get("type", "")).lower() == "password")
    if pw_count != 1:
        return False
    for f in fields:
        is_select = str(f.get("tag", "")).lower() in {"select", "mat-select"} or \
            str(f.get("type", "")).lower() == "select" or str(f.get("role", "")).lower() == "combobox"
        if is_select and bool(f.get("required")):
            return False
    return True


def _login_credentials(auth: AuthConfig) -> dict[str, str]:
    """Credential map handed to the planner: username/password + extra fields."""
    creds: dict[str, str] = {}
    if auth.username:
        creds["username"] = auth.username
    if auth.password:
        creds["password"] = auth.password
    for k, v in (auth.extra_fields or {}).items():
        if v is not None:
            creds[str(k)] = str(v)
    return creds


async def _bounded(coro, timeout: float = _LOGIN_ACTION_TIMEOUT_S):
    """Run a single login interaction under a hard timeout (never hang login)."""
    return await asyncio.wait_for(coro, timeout=timeout)


async def _execute_login_plan(page, actions: list[dict]) -> None:
    """Execute a planner action list deterministically.

    Each step is bounded so one stuck control can't wedge the whole login.
    Values are never logged (they include the password); only action+selector.
    A navigation triggered mid-step (context destroyed) is treated as success
    for that step — post-plan verification decides the real outcome.
    """
    for step in actions:
        action = step.get("action")
        selector = step.get("selector") or ""
        value = step.get("value") or ""
        if not selector:
            continue
        log.info("login step: %s %s", action, selector)
        try:
            if action == "fill":
                await _bounded(page.fill(selector, value))
            elif action == "select":
                await _bounded(_select_option(page, selector, value))
            elif action == "click":
                await _bounded(_click(page, selector))
            elif action == "press":
                await _bounded(page.press(selector, value or "Enter"))
        except TimeoutError:
            log.debug("login step timed out: %s %s", action, selector)
        except Exception as exc:
            if _navigation_in_progress(exc):
                # The step caused navigation — fine, stop running further steps
                # against a torn-down context and let verification take over.
                return
            log.debug("login step failed (%s): %s %s", type(exc).__name__, action, selector)


async def _select_option(page, selector: str, value: str) -> None:
    """Choose an option in a <select>, tolerant of value-vs-label and dropdowns."""
    try:
        await page.select_option(selector, value=value)
        return
    except Exception:
        pass
    try:
        await page.select_option(selector, label=value)
        return
    except Exception:
        pass
    # Custom dropdown (mat-select / combobox): open it then click a matching option.
    try:
        await page.click(selector, timeout=3000)
        await page.wait_for_timeout(150)
        option = page.get_by_role("option", name=value)
        await option.first.click(timeout=3000)
    except Exception:
        log.debug("login: could not select %r in %s", value, selector)


async def _click(page, selector: str) -> None:
    el = await page.query_selector(selector)
    if el:
        await el.click(timeout=3000)


async def _settle_after_submit(engine) -> None:
    try:
        await engine.page.wait_for_load_state(
            "domcontentloaded", timeout=engine.config.nav_timeout_ms
        )
    except Exception:
        pass
    await engine.wait_settled()


async def _deterministic_login(engine, auth: AuthConfig, before_url: str) -> bool:
    """Legacy path: detect user/pass fields, fill, submit, verify (zero tokens)."""
    page = engine.page
    user_sel, pw_sel = await _detect_fields(page, auth)
    if not pw_sel:
        log.warning("login: no password field found — deterministic path cannot proceed")
        return False
    if not user_sel:
        log.warning("login: no username field detected — deterministic path cannot proceed")
        return False
    log.info("login: fields detected (user=%s, pass=%s)", user_sel, pw_sel)
    try:
        await page.fill(user_sel, auth.username)
        await page.fill(pw_sel, auth.password)
    except Exception as exc:
        log.warning("login: could not fill fields (%s)", type(exc).__name__)
        return False
    if not await _submit_login_form(page, pw_sel):
        log.warning("login: found no way to submit the form")
        return False
    await _settle_after_submit(engine)
    return await _looks_logged_in(page, auth, before_url)


async def _agent_login(
    engine, auth: AuthConfig, client: LLMClient, structured: dict, before_url: str
) -> bool:
    """Agent path: plan from structured DOM, execute, verify; loop for multi-step."""
    page = engine.page
    creds = _login_credentials(auth)
    prev: str | None = None
    llm_calls = 0
    for step in range(max(1, auth.login_max_steps)):
        if llm_calls >= max(1, auth.login_max_llm_calls):
            log.info("login: reached login_max_llm_calls (%d)", auth.login_max_llm_calls)
            break
        plan = await plan_login(structured, creds, client, prev_attempt=prev)
        llm_calls += 1
        if plan.get("blocked"):
            log.warning("login: agent reports blocked — %s", plan.get("blocked_reason"))
            return False
        actions = plan.get("actions") or []
        if not actions:
            log.info("login: agent returned no actions (step %d)", step + 1)
            break
        await _execute_login_plan(page, actions)
        await _settle_after_submit(engine)
        if await _looks_logged_in(page, auth, before_url):
            return True
        # Not confirmed yet — could be a later step (e.g. password screen after
        # "Next"). Re-read the DOM and let the planner continue.
        structured = await extract_interactions(page)
        prev = "; ".join(f"{a['action']} {a['selector']}" for a in actions)[:300]
    return await _looks_logged_in(page, auth, before_url)


async def _maybe_reuse_session(engine, auth: AuthConfig, login_url: str) -> bool:
    """When a storage_state was loaded, check if we're already logged in.

    Navigates to the login page; a live session typically redirects away from it
    (or the password field is absent), which `_looks_logged_in` reports as True.
    Returns True if we can skip the login entirely.
    """
    if not getattr(engine, "storage_state_loaded", False):
        return False
    try:
        await engine.goto(login_url)
    except Exception:
        return False
    if await _looks_logged_in(engine.page, auth, login_url):
        log.info("login: reusing stored session (already authenticated, now at %s)",
                 engine.page.url)
        return True
    return False


async def perform_login(engine, auth: AuthConfig, client: LLMClient | None = None) -> bool:
    """Drive the login form. Returns True on apparent success.

    Picks the deterministic or agent path per `auth.login_mode` and the shape of
    the form. Logs each step. Raises LoginError only on an explicit failure_text
    match; a soft failure (couldn't find fields / verification negative / blocked)
    returns False so the caller can decide whether to continue unauthenticated.
    """
    if not auth.enabled:
        return False
    if not auth.username or not auth.password:
        log.warning("auth enabled but username/password missing — skipping login")
        return False

    page = engine.page
    login_url = auth.login_url or engine.config.target_url

    # Reuse a persisted session if one was loaded and is still valid.
    if await _maybe_reuse_session(engine, auth, login_url):
        await _persist_session(engine, auth)
        return True

    log.info("login: navigating to %s", login_url)
    await engine.goto(login_url)
    before_url = page.url

    structured = await extract_interactions(page)

    # MFA/OTP/CAPTCHA — stop rather than submit something useless.
    blocker = _detect_login_blocker(structured)
    if blocker:
        log.error("login STOPPED for %s — %s (cannot be automated)", auth.username, blocker)
        return False

    client_usable = client is not None and client.enabled
    mode = auth.login_mode
    use_agent = client_usable and (
        mode == "always" or (mode == "auto" and not _is_trivial_login(structured, auth))
    )

    ok = False
    if use_agent:
        log.info("login: using agent planner (mode=%s)", mode)
        ok = await _agent_login(engine, auth, client, structured, before_url)
    else:
        ok = await _deterministic_login(engine, auth, before_url)
        # Fall back to the agent when deterministic didn't confirm — but only if
        # the failure isn't an explicit bad-credential signal (the agent can't
        # fix wrong creds) and the agent is actually available.
        if not ok and client_usable and mode != "never" and not await _explicit_failure(page, auth):
            log.info("login: deterministic path unconfirmed — trying agent planner")
            structured = await extract_interactions(page)
            ok = await _agent_login(engine, auth, client, structured, before_url)

    if ok:
        log.info("login OK as %s (session established, now at %s)", auth.username, page.url)
        await _persist_session(engine, auth)
        return True

    if await _explicit_failure(page, auth):
        log.error("login FAILED for %s (failure_text matched)", auth.username)
        raise LoginError(f"login failed for {auth.username}")
    log.warning("login UNCERTAIN for %s — continuing; check the report", auth.username)
    return False


async def _explicit_failure(page, auth: AuthConfig) -> bool:
    """True only when a configured failure_text is present in the page body."""
    if not auth.failure_text:
        return False
    try:
        body = await page.evaluate(
            "() => document.body ? document.body.innerText : ''"
        ) or ""
    except Exception:
        return False
    return auth.failure_text.lower() in body.lower()


async def _persist_session(engine, auth: AuthConfig) -> None:
    """Write the authenticated storage_state to disk when configured."""
    if not auth.storage_state_path:
        return
    saver = getattr(engine, "save_storage_state", None)
    if saver is None:
        return
    try:
        await saver(auth.storage_state_path)
        log.info("login: saved session storage_state to %s", auth.storage_state_path)
    except Exception as exc:
        log.warning("login: could not save storage_state (%s)", type(exc).__name__)
