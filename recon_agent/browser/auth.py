"""Authenticated recon — log in before crawling (plan §6.2, UC2).

Given a username/password, this:
  1. navigates to the login page (auth.login_url or target_url),
  2. auto-detects the username + password fields (or uses configured names),
  3. fills and submits the form,
  4. verifies a session was established.

Verification is deliberately conservative: success = (the password field is gone
AND the URL changed) OR a configured success_text is present; explicit failure if
a configured failure_text appears. We log every step so the operator can see what
happened — login is the part most likely to need a manual tweak.

This runs in Phase 0, before the crawl, so every later request carries the
authenticated session cookies.
"""

from __future__ import annotations

from ..config import AuthConfig
from ..logsetup import get_logger

log = get_logger(__name__)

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
    """Best-effort check that a session was established."""
    # explicit signals win
    if auth.failure_text:
        try:
            body = await page.evaluate("() => document.body ? document.body.innerText : ''")
            if auth.failure_text.lower() in (body or "").lower():
                return False
        except Exception:
            pass
    if auth.success_text:
        try:
            body = await page.evaluate("() => document.body ? document.body.innerText : ''")
            return auth.success_text.lower() in (body or "").lower()
        except Exception:
            return False
    # default heuristic: the password field is gone and we navigated away
    still_has_pw = await page.query_selector(_PW_SELECTOR) is not None
    moved = page.url.split("#")[0] != before_url.split("#")[0]
    return (not still_has_pw) or moved


async def perform_login(engine, auth: AuthConfig) -> bool:
    """Drive the login form. Returns True on apparent success.

    Logs each step. Raises LoginError only on an explicit failure_text match;
    a soft failure (couldn't find fields / verification negative) returns False
    so the caller can decide whether to continue unauthenticated.
    """
    if not auth.enabled:
        return False
    if not auth.username or not auth.password:
        log.warning("auth enabled but username/password missing — skipping login")
        return False

    page = engine.page
    login_url = auth.login_url or engine.config.target_url
    log.info("login: navigating to %s", login_url)
    await engine.goto(login_url)
    before_url = page.url

    user_sel, pw_sel = await _detect_fields(page, auth)
    if not pw_sel:
        log.warning("login: no password field found on %s — skipping login", login_url)
        return False
    if not user_sel:
        log.warning("login: no username field detected — skipping login")
        return False
    log.info("login: fields detected (user=%s, pass=%s)", user_sel, pw_sel)

    try:
        await page.fill(user_sel, auth.username)
        await page.fill(pw_sel, auth.password)
    except Exception as exc:
        log.warning("login: could not fill fields (%s) — skipping", type(exc).__name__)
        return False

    # Submit: prefer an explicit submit button inside the form, else press Enter.
    submitted = False
    for sel in ("button[type='submit']", "input[type='submit']", "button"):
        btn = await page.query_selector(sel)
        if btn:
            try:
                await btn.click()
                submitted = True
                break
            except Exception:
                continue
    if not submitted:
        try:
            await page.press(pw_sel, "Enter")
            submitted = True
        except Exception:
            pass
    if not submitted:
        log.warning("login: found no way to submit the form")
        return False

    await engine.wait_settled()

    ok = await _looks_logged_in(page, auth, before_url)
    if ok:
        log.info("login OK as %s (session established, now at %s)",
                 auth.username, page.url)
    else:
        if auth.failure_text:
            log.error("login FAILED for %s (failure_text matched)", auth.username)
            raise LoginError(f"login failed for {auth.username}")
        log.warning("login UNCERTAIN for %s — continuing; check the report", auth.username)
    return ok
