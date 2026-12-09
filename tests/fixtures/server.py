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

import argparse
import json
import threading
from collections import Counter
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

    # --- GET ------------------------------------------------------------------

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/login":
            return self._send(200, _LOGIN_HTML.encode(), "text/html")

        if path == "/static/app.js":
            body = (_SPA_DIR / "app.js").read_bytes()
            return self._send(200, body, "application/javascript")

        if path == "/static/lazy.js":
            body = (_SPA_DIR / "lazy.js").read_bytes()
            return self._send(200, body, "application/javascript")

        if path == "/static/worker.js":
            body = (_SPA_DIR / "worker.js").read_bytes()
            return self._send(200, body, "application/javascript")

        if path == "/frame-page":
            body = b"<html><body><script>fetch('/api/frame/loaded')</script></body></html>"
            return self._send(200, body, "text/html")

        if path == "/popup-page":
            body = b"<html><body><script>fetch('/api/popup/loaded')</script></body></html>"
            return self._send(200, body, "text/html")

        if path == "/anchor-page":
            body = (
                b"<html><body><nav><a href='#section-one'>One</a>"
                b"<a href='#section-two'>Two</a></nav>"
                b"<h2 id='section-one'>One</h2><h2 id='section-two'>Two</h2>"
                b"</body></html>"
            )
            return self._send(200, body, "text/html")

        if path == "/button-page":
            return self._send(200, b'<a href="/button-child">Next page</a>', "text/html")

        if path == "/button-child":
            return self._send(200, b"<h1>Next page</h1>", "text/html")

        if path == "/robots.txt":
            return self._send(200, b"User-agent: *\nDisallow: /private\n", "text/plain")

        if path == "/sitemap.xml":
            body = (
                f'<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                f"<url><loc>http://127.0.0.1:{self.server.server_port}/sitemap-only</loc></url>"
                "</urlset>"
            ).encode()
            return self._send(200, body, "application/xml")

        if path == "/openapi.json":
            body = json.dumps(
                {
                    "openapi": "3.0.3",
                    "paths": {
                        "/api/spec-only/{id}": {
                            "get": {"parameters": [{"name": "id", "in": "path"}]},
                            "post": {
                                "requestBody": {
                                    "content": {
                                        "application/json": {
                                            "schema": {
                                                "type": "object",
                                                "properties": {"name": {"type": "string"}},
                                            }
                                        }
                                    }
                                }
                            },
                        }
                    },
                }
            ).encode()
            return self._send(200, body, "application/json")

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
            self.server.request_counts[path] += 1
            code = 401 if path == "/api/secret/keys" else 200
            return self._send(code, json.dumps({"ok": code == 200}).encode(),
                              "application/json")

        # all other routes -> SPA shell (client-side routing)
        body = (_SPA_DIR / "index.html").read_bytes()
        return self._send(200, body, "text/html")

    # --- POST -----------------------------------------------------------------

    def do_POST(self):
        path = self.path.split("?")[0]
        self.server.request_counts[path] += 1

        if path == "/login":
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode() if length else ""
            form = parse_qs(raw)
            user = (form.get("username") or [""])[0]
            pw = (form.get("password") or [""])[0]
            if user == _VALID_USER and pw == _VALID_PASS:
                # set cookie + redirect to the (now-visible) secret dashboard
                self.send_response(302)
                self.send_header(
                    "Set-Cookie",
                    f"{_SESSION_COOKIE}={_SESSION_VALUE}; Path=/",
                )
                self.send_header("Location", "/dashboard-secret")
                self.end_headers()
                return
            # bad creds
            return self._send(200,
                              b"<!doctype html><html><body>Invalid credentials"
                              b'<form action="/login" method="post">'
                              b'<input name="username"><input name="password" '
                              b'type="password"></form></body></html>',
                              "text/html")

        if path.startswith("/api/") or path == "/graphql":
            return self._send(200, json.dumps({"created": True}).encode(),
                              "application/json")
        return self._send(404, b"not found", "text/plain")


class FixtureServer:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.request_counts = Counter()
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def request_counts(self):
        return self.httpd.request_counts

    def __enter__(self) -> FixtureServer:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local demo SPA and mock API.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), _Handler) as server:
        server.request_counts = Counter()
        print(f"Fixture: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
