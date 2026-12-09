"""Passive network collectors (plan §6.1) — 0 token.

Wires Playwright's passive request/response/websocket events into the
EndpointStore. This is the workhorse of recon: every XHR/fetch/WebSocket the app
makes on the wire is captured here, with response status codes.

Deliberately uses page.on(...) listeners, NOT page.route(): route is for
intercept/modify and would serialize the whole network through Python (slow,
hang-prone). Listeners are passive and give us response status for free.

Scope is enforced here: out-of-scope requests are not stored (and the engine can
additionally abort them with a single route — see engine.py).
"""

from __future__ import annotations

import json
import re
from urllib.parse import unquote, urljoin, urlparse, urlsplit

from ..safety.scope import ScopeGuard
from ..store.endpoint_store import EndpointStore

# Resource types that are "real" recon targets vs static noise.
_INTERESTING = {"xhr", "fetch", "websocket", "eventsource", "document"}
_BLOCKING_DOCUMENT_STATUSES = {403, 429, 503}


def _semantic_resource_type(resource_type: str, headers: dict) -> str:
    """Distinguish UI transport requests before a response is available."""
    if resource_type not in {"fetch", "xhr"}:
        return resource_type
    normalized = {str(key).lower(): str(value).lower() for key, value in headers.items()}
    accept = normalized.get("accept", "")
    accepts_ui_payload = any(
        media_type in accept
        for media_type in ("text/html", "application/xhtml+xml", "text/x-component")
    )
    carries_router_state = any(
        "router" in key and "state" in key for key in normalized
    )
    if accepts_ui_payload or carries_router_state:
        return "navigation"
    return resource_type


def _param_names(
    url: str, post_data: str | None, content_type: str | None = None
) -> tuple[str, ...]:
    """Collect query keys and top-level body keys for a stable signature.

    Body parsing is content-aware. Parsing JSON as URL-encoded data turns the
    entire serialized object into a bogus parameter name and prevents GraphQL
    operations from merging.
    """
    from urllib.parse import parse_qsl

    names: set[str] = set()
    q = urlparse(url).query
    if q:
        names.update(k for k, _ in parse_qsl(q, keep_blank_values=True))
    if post_data:
        stripped = post_data.strip()
        media_type = (content_type or "").split(";", 1)[0].strip().lower()
        is_json = media_type == "application/json" or media_type.endswith("+json")
        if is_json or stripped.startswith(("{", "[")):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    names.update(str(k) for k in obj.keys())
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            names.update(str(k) for k in item.keys())
            except Exception:
                pass
        elif media_type in {"", "application/x-www-form-urlencoded"}:
            try:
                names.update(k for k, _ in parse_qsl(post_data, keep_blank_values=True))
            except Exception:
                pass
    return tuple(sorted(names))


def _operation_names(post_data: str | None) -> tuple[str, ...]:
    """Extract GraphQL operation names from single or batched JSON payloads."""
    if not post_data:
        return ()
    try:
        payload = json.loads(post_data)
    except (TypeError, ValueError):
        return ()
    items = payload if isinstance(payload, list) else [payload]
    names: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("operationName"):
            names.add(str(item["operationName"]))
            continue
        query = item.get("query")
        if isinstance(query, str):
            match = re.search(
                r"\b(?:query|mutation|subscription)\s+([A-Za-z_]\w*)", query
            )
            if match:
                names.add(match.group(1))
    return tuple(sorted(names))


class NetworkCollector:
    """Attach to a Playwright page and stream network events into the store."""

    def __init__(
        self,
        store: EndpointStore,
        scope: ScopeGuard,
        *,
        challenge_url_patterns: tuple[str, ...] | list[str] = (),
        challenge_status_codes: set[int] | frozenset[int] = frozenset(),
    ):
        self.store = store
        self.scope = scope
        self.script_urls: list[str] = []
        self._seen_script_urls: set[str] = set()
        self._attached_pages: set[int] = set()
        self._observed_endpoint_keys: list[str] = []
        self.consecutive_blocked_documents = 0
        self.challenge_detected = False
        self.challenge_url: str | None = None
        self._challenge_url_patterns = tuple(
            re.compile(pattern, re.IGNORECASE)
            for pattern in challenge_url_patterns
        )
        self._challenge_status_codes = frozenset(challenge_status_codes)

    def mark(self) -> int:
        """Return a cursor for route-to-request trigger attribution."""
        return len(self._observed_endpoint_keys)

    def keys_since(self, marker: int) -> list[str]:
        """Return unique endpoint keys observed since ``marker`` in order."""
        return list(dict.fromkeys(self._observed_endpoint_keys[marker:]))

    def _notice_challenge(self, url: str, status: int | None = None) -> None:
        if (
            any(pattern.search(url) for pattern in self._challenge_url_patterns)
            or status in self._challenge_status_codes
        ):
            self.challenge_detected = True
            self.challenge_url = url

    def _record_script(self, url: str) -> None:
        """Remember a script once while preserving network discovery order."""
        if url not in self._seen_script_urls:
            self._seen_script_urls.add(url)
            self.script_urls.append(url)

    def attach_context(self, context) -> None:
        """Capture traffic from every page/frame/worker in the browser context."""
        context.on("request", self._on_request)
        context.on("response", self._on_response)
        context.on("page", self.attach_page)
        for page in context.pages:
            self.attach_page(page)

    def attach_page(self, page) -> None:
        """Attach page-only events (currently WebSocket) exactly once."""
        marker = id(page)
        if marker in self._attached_pages:
            return
        self._attached_pages.add(marker)
        page.on("websocket", self._on_websocket)

    # --- handlers (sync callbacks; Playwright invokes them) -------------------

    def _on_request(self, request) -> None:
        try:
            url = request.url
            if not self.scope.in_scope(url):
                return
            self._notice_challenge(url)
            rtype = request.resource_type
            if rtype == "script":
                self._record_script(url)
                return
            if rtype not in _INTERESTING:
                return
            method = "WS" if rtype == "websocket" else request.method
            semantic_type = _semantic_resource_type(rtype, request.headers)
            post_data = request.post_data
            endpoint = self.store.add_api(
                method,
                url,
                resource_type=semantic_type,
                source="network",
                param_names=_param_names(
                    url,
                    post_data,
                    request.headers.get("content-type", ""),
                ),
                operation_names=_operation_names(post_data),
            )
            self._observed_endpoint_keys.append(endpoint.key())
        except Exception:
            # Never let a collector error break navigation.
            pass

    def _on_response(self, response) -> None:
        try:
            url = response.url
            if not self.scope.in_scope(url):
                return
            req = response.request
            self._notice_challenge(url, response.status)
            if req.resource_type == "document":
                if response.status in _BLOCKING_DOCUMENT_STATUSES:
                    self.consecutive_blocked_documents += 1
                else:
                    self.consecutive_blocked_documents = 0
            if req.resource_type == "script":
                self._record_script(url)
                return
            if req.resource_type not in _INTERESTING:
                return
            method = "WS" if req.resource_type == "websocket" else req.method
            self.store.attach_response(
                method,
                url,
                response.status,
                getattr(response, "headers", {}).get("content-type", ""),
                param_names=_param_names(
                    url, req.post_data, req.headers.get("content-type", "")
                ),
            )
        except Exception:
            pass

    def _on_websocket(self, ws) -> None:
        try:
            if not self.scope.in_scope(ws.url):
                return
            self.store.add_api("WS", ws.url, resource_type="websocket", source="network")
        except Exception:
            pass


async def drain_init_calls(page, store: EndpointStore, scope: ScopeGuard) -> None:
    """Read window.__recon.calls (from init_scripts.js) for call-site supplement.

    Browser events establish network evidence. Calls from this hook are
    candidates unless a matching network observation corroborates them.
    """
    try:
        data = await page.evaluate(
            "() => Array.isArray(window.__recon?.calls) ? window.__recon.calls.splice(0) : []"
        )
    except Exception:
        return
    for call in data or []:
        if not isinstance(call, dict):
            continue
        url = call.get("url")
        if not isinstance(url, str) or not url:
            continue
        try:
            abs_url = urljoin(page.url, url)
            if urlsplit(abs_url).scheme not in {"http", "https", "ws", "wss"}:
                continue
            if not scope.in_scope(abs_url) or not scope.allowed_by_robots(abs_url):
                continue
        except ValueError:
            continue
        call_type = call.get("type") or "xhr"
        rtype = {
            "fetch": "fetch",
            "websocket": "websocket",
            "beacon": "beacon",
        }.get(call_type, "xhr")
        store.add_api(
            call.get("method", "GET") or "GET",
            abs_url,
            resource_type=rtype,
            source="runtime_call",
        )


async def drain_routes(page, store: EndpointStore) -> list[str]:
    """Read window.__recon.routes (SPA route changes) into the store.

    Returns the list of newly-seen route paths (for the nav queue).
    """
    try:
        data = await page.evaluate(
            "() => Array.isArray(window.__recon?.routes) ? window.__recon.routes.splice(0) : []"
        )
    except Exception:
        return []
    new_paths: list[str] = []
    for entry in data or []:
        path = entry.get("path") if isinstance(entry, dict) else None
        if not path:
            continue
        via = entry.get("type", "pushState")
        # Only genuine client-side transitions are route DISCOVERIES. An "initial"
        # entry just reflects a full-page load we already navigated to (and the
        # network collector already records those as document endpoints) — folding
        # it in here would mis-record API responses (e.g. a GET form landing on
        # /api/v1/search) as UI routes, violating the route/endpoint split.
        if via == "initial":
            continue
        # Frameworks frequently call replaceState for ordinary documentation
        # anchors. If the fragment targets an element in the current document,
        # it is scroll state rather than a SPA route and must not enter the queue.
        try:
            resolved = urlsplit(urljoin(page.url, path))
            current = urlsplit(page.url)
            fragment = resolved.fragment
            router_hash = fragment.startswith(("/", "!"))
            same_document = (
                resolved.scheme == current.scheme
                and resolved.netloc == current.netloc
                and resolved.path == current.path
                and resolved.query == current.query
            )
            if fragment and not router_hash and same_document:
                target = unquote(fragment)
                target_exists = await page.evaluate(
                    "(id) => Boolean(document.getElementById(id) || "
                    "document.getElementsByName(id).length)",
                    target,
                )
                if target in {"", "top"} or target_exists:
                    continue
        except Exception:
            pass
        if not store.has_route(path):
            store.add_route(path, discovered_via=via)
            new_paths.append(path)
    return new_paths
