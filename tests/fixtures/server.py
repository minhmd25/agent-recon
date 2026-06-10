"""Tiny offline HTTP server for e2e tests — serves the fixture SPA + fake API.

No external deps (stdlib http.server). Runs in a background thread on an
ephemeral port. /api/* returns JSON 200 (or 401 for one path, to exercise status
collection); everything else serves the SPA index (client-side routing) or the
static app.js.

Also models a simple session login (for the authenticated-recon tests):
  - GET  /login          -> a server-rendered login form (username + password)
  - POST /login          -> sets a session cookie on correct creds, redirects /
  - GET  /dashboard-secret (and /api/v1/secret/*) -> 200 only with the cookie,
                            otherwise 401. This proves the crawl saw more once
                            authenticated.
Valid credential: alice / s3cret.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

_SPA_DIR = Path(__file__).parent / "spa"

_VALID_USER = "alice"
_VALID_PASS = "s3cret"
_SESSION_COOKIE = "recon_sess"
_SESSION_VALUE = "valid-session-token"

_LOGIN_HTML = """<!doctype html><html><head><title>Login</title></head><body>
<h1>Sign in</h1>
<form id="loginform" action="/login" method="post">
  <input name="username" type="text" placeholder="username" />
  <input name="password" type="password" placeholder="password" />
  <button type="submit">Log in</button>
</form>
</body></html>"""

# Multi-tenant login: a required company/tenant <select> the deterministic path
# cannot fill (it would pick the empty first option). Session only granted when
# tenant == "acme", so a passing login proves the agent set the dropdown.
_LOGIN_TENANT_HTML = """<!doctype html><html><head><title>Login</title></head><body>
<h1>Sign in</h1>
<form id="loginform" action="/login-tenant" method="post">
  <input name="username" type="text" placeholder="username" />
  <input name="password" type="password" placeholder="password" />
  <select name="tenant" required>
    <option value="">-- choose company --</option>
    <option value="acme">Acme Corp</option>
    <option value="globex">Globex</option>
  </select>
  <button type="submit">Log in</button>
</form>
</body></html>"""

# Login that demands a one-time code (a second factor we cannot supply) — the
# agent must DETECT and STOP rather than submit a bogus OTP.
_LOGIN_MFA_HTML = """<!doctype html><html><head><title>Login</title></head><body>
<h1>Sign in</h1>
<form id="loginform" action="/login-mfa" method="post">
  <input name="username" type="text" placeholder="username" />
  <input name="password" type="password" placeholder="password" />
  <input name="otp" type="text" placeholder="One-time verification code" />
  <button type="submit">Log in</button>
</form>
</body></html>"""

# Two-step login (email → Next → password), the Google/Microsoft pattern. Step 1
# shows only an email field; submitting it reveals the password screen. The
# deterministic path (which needs a password field up front) cannot do this — the
# agent must plan step 1, re-read the DOM, then plan step 2.
_LOGIN_2STEP_EMAIL_HTML = """<!doctype html><html><head><title>Login</title></head><body>
<h1>Sign in</h1>
<form id="loginform" action="/login-2step" method="post">
  <input name="username" type="text" placeholder="email" />
  <button type="submit">Next</button>
</form>
</body></html>"""

_LOGIN_2STEP_PASS_HTML = """<!doctype html><html><head><title>Login</title></head><body>
<h1>Enter password</h1>
<form id="loginform" action="/login-2step" method="post">
  <input name="username" type="hidden" value="alice" />
  <input name="password" type="password" placeholder="password" />
  <button type="submit">Log in</button>
</form>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    # --- helpers --------------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str, extra_headers=None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _is_authed(self) -> bool:
        cookie = self.headers.get("Cookie", "")
        return f"{_SESSION_COOKIE}={_SESSION_VALUE}" in cookie

    def _redirect(self, location: str, set_cookie: str | None = None) -> None:
        self.send_response(302)
        if set_cookie:
            self.send_header("Set-Cookie", set_cookie)
        self.send_header("Location", location)
        self.end_headers()

    def _grant_cookie(self) -> str:
        return f"{_SESSION_COOKIE}={_SESSION_VALUE}; Path=/"

    # --- GET ------------------------------------------------------------------

    def do_GET(self):
        path = self.path.split("?")[0]

        # A live session redirects away from any login page — this is what lets a
        # reused storage_state be detected as "already logged in".
        if path in ("/login", "/login-tenant", "/login-mfa", "/login-2step") and self._is_authed():
            return self._redirect("/dashboard-secret")

        if path == "/login":
            return self._send(200, _LOGIN_HTML.encode(), "text/html")
        if path == "/login-tenant":
            return self._send(200, _LOGIN_TENANT_HTML.encode(), "text/html")
        if path == "/login-mfa":
            return self._send(200, _LOGIN_MFA_HTML.encode(), "text/html")
        if path == "/login-2step":
            # Step 1: only the email field is shown until "Next" is submitted.
            return self._send(200, _LOGIN_2STEP_EMAIL_HTML.encode(), "text/html")

        if path == "/static/app.js":
            body = (_SPA_DIR / "app.js").read_bytes()
            return self._send(200, body, "application/javascript")

        if path == "/robots.txt":
            return self._send(200, b"User-agent: *\nDisallow: /private\n", "text/plain")

        # Protected resources: require the session cookie.
        if path == "/dashboard-secret" or path.startswith("/api/v1/secret/"):
            if not self._is_authed():
                return self._send(401, json.dumps({"error": "unauthorized"}).encode(),
                                  "application/json")
            if path == "/dashboard-secret":
                return self._send(
                    200,
                    b"<!doctype html><html><body><h1>Secret Dashboard</h1>"
                    b'<a href="/api/v1/secret/data">data</a></body></html>',
                    "text/html",
                )
            return self._send(200, json.dumps({"secret": True}).encode(),
                              "application/json")

        if path.startswith("/api/"):
            code = 401 if path == "/api/secret/keys" else 200
            return self._send(code, json.dumps({"ok": code == 200}).encode(),
                              "application/json")

        # all other routes -> SPA shell (client-side routing)
        body = (_SPA_DIR / "index.html").read_bytes()
        return self._send(200, body, "text/html")

    # --- POST -----------------------------------------------------------------

    def do_POST(self):
        path = self.path.split("?")[0]

        if path == "/login-2step":
            # Step 1 (email only) → re-render with the password screen. Step 2
            # (password present) → grant the session on correct creds.
            self.server.login_post_count = getattr(self.server, "login_post_count", 0) + 1
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode() if length else ""
            form = parse_qs(raw)
            user = (form.get("username") or [""])[0]
            pw = (form.get("password") or [None])[0]
            if pw is None:
                # email submitted; advance to the password screen
                return self._send(200, _LOGIN_2STEP_PASS_HTML.encode(), "text/html")
            if user == _VALID_USER and pw == _VALID_PASS:
                return self._redirect("/dashboard-secret", set_cookie=self._grant_cookie())
            return self._send(200,
                              b"<!doctype html><html><body>Invalid credentials"
                              b"</body></html>", "text/html")

        if path in ("/login", "/login-tenant", "/login-mfa"):
            # Count every login submission so tests can assert a reused session
            # skipped the form entirely.
            self.server.login_post_count = getattr(self.server, "login_post_count", 0) + 1
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode() if length else ""
            form = parse_qs(raw)
            user = (form.get("username") or [""])[0]
            pw = (form.get("password") or [""])[0]
            tenant = (form.get("tenant") or [""])[0]
            ok_creds = user == _VALID_USER and pw == _VALID_PASS
            # The tenant variant additionally requires the right company picked.
            if path == "/login-tenant":
                ok_creds = ok_creds and tenant == "acme"
            if ok_creds:
                return self._redirect("/dashboard-secret", set_cookie=self._grant_cookie())
            # bad creds / missing tenant
            return self._send(200,
                              b"<!doctype html><html><body>Invalid credentials"
                              b'<form action="/login" method="post">'
                              b'<input name="username"><input name="password" '
                              b'type="password"></form></body></html>',
                              "text/html")

        if path.startswith("/api/"):
            return self._send(200, json.dumps({"created": True}).encode(),
                              "application/json")
        return self._send(404, b"not found", "text/plain")


class FixtureServer:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.login_post_count = 0
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def login_post_count(self) -> int:
        """How many times a login form was POSTed (for session-reuse tests)."""
        return getattr(self.httpd, "login_post_count", 0)

    def __enter__(self) -> FixtureServer:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
