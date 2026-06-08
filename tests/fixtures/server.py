"""Tiny offline HTTP server for e2e tests — serves the fixture SPA + fake API.

No external deps (stdlib http.server). Runs in a background thread on an
ephemeral port. /api/* returns JSON 200 (or 401 for one path, to exercise status
collection); everything else serves the SPA index (client-side routing) or the
static app.js.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_SPA_DIR = Path(__file__).parent / "spa"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/static/app.js":
            body = (_SPA_DIR / "app.js").read_bytes()
            return self._send(200, body, "application/javascript")
        if path == "/robots.txt":
            return self._send(200, b"User-agent: *\nDisallow: /private\n", "text/plain")
        if path.startswith("/api/"):
            code = 401 if path == "/api/secret/keys" else 200
            return self._send(code, json.dumps({"ok": code == 200}).encode(),
                              "application/json")
        # all other routes -> SPA shell (client-side routing)
        body = (_SPA_DIR / "index.html").read_bytes()
        return self._send(200, body, "text/html")

    def do_POST(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/"):
            return self._send(200, json.dumps({"created": True}).encode(),
                              "application/json")
        return self._send(404, b"not found", "text/plain")


class FixtureServer:
    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> FixtureServer:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
