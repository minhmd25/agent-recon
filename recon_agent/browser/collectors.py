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

from urllib.parse import urlparse

from ..safety.scope import ScopeGuard
from ..store.endpoint_store import EndpointStore

# Resource types that are "real" recon targets vs static noise.
_INTERESTING = {"xhr", "fetch", "websocket", "document"}


# Cap recursion into nested JSON bodies so a deep/bulk payload (GraphQL, a
# Moodle service array) can't add an unbounded pile of keys to the signature.
_JSON_KEY_DEPTH = 4


def _json_body_keys(obj, depth: int = 0) -> set[str]:
    """Leaf+object KEY names from a parsed JSON body (recursing, depth-capped).

    Returns only the *key* strings (e.g. ``index``, ``methodname``, ``component``)
    — never the serialized values — so a body like
    ``[{"index":0,"methodname":"core_get_string","args":{...}}]`` contributes the
    real param keys, not the whole blob.
    """
    names: set[str] = set()
    if depth > _JSON_KEY_DEPTH:
        return names
    if isinstance(obj, dict):
        for k, v in obj.items():
            names.add(str(k))
            names |= _json_body_keys(v, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            names |= _json_body_keys(item, depth + 1)
    return names


def _param_names(url: str, post_data: str | None) -> tuple[str, ...]:
    """Collect query keys + (best-effort) body keys for the dedup signature.

    JSON bodies are parsed FIRST and reduced to their key names. Only when the
    body is not JSON and actually looks urlencoded do we fall back to parse_qsl
    — feeding a JSON string to parse_qsl returns the entire blob as a single
    "key", which used to pollute param_names (and thus the dedup key).
    """
    from urllib.parse import parse_qsl

    names: set[str] = set()
    q = urlparse(url).query
    if q:
        names.update(k for k, _ in parse_qsl(q, keep_blank_values=True))

    if post_data:
        stripped = post_data.strip()
        parsed_json = None
        if stripped[:1] in "{[":
            try:
                import json

                parsed_json = json.loads(stripped)
            except Exception:
                parsed_json = None
        if parsed_json is not None:
            names |= _json_body_keys(parsed_json)
        elif "=" in stripped:
            # genuine urlencoded body (never run on something that JSON-parsed)
            names.update(k for k, _ in parse_qsl(stripped, keep_blank_values=True))

    # Serialized-blob guard: a real scalar param key never contains JSON
    # structure punctuation. Drops anything that slipped through as a fragment.
    names = {n for n in names if n and not any(c in n for c in '{}[]":,')}
    return tuple(sorted(names))


class NetworkCollector:
    """Attach to a Playwright page and stream network events into the store."""

    def __init__(self, store: EndpointStore, scope: ScopeGuard):
        self.store = store
        self.scope = scope

    def attach(self, page) -> None:
        page.on("request", self._on_request)
        page.on("response", self._on_response)
        page.on("websocket", self._on_websocket)

    # --- handlers (sync callbacks; Playwright invokes them) -------------------

    def _on_request(self, request) -> None:
        try:
            url = request.url
            if not self.scope.in_scope(url):
                return
            rtype = request.resource_type
            if rtype not in _INTERESTING:
                return
            self.store.add_api(
                request.method,
                url,
                resource_type=rtype,
                source="network",
                param_names=_param_names(url, request.post_data),
                content_type=request.headers.get("content-type"),
            )
        except Exception:
            # Never let a collector error break navigation.
            pass

    def _on_response(self, response) -> None:
        try:
            url = response.url
            if not self.scope.in_scope(url):
                return
            req = response.request
            if req.resource_type not in _INTERESTING:
                return
            self.store.attach_status(req.method, url, response.status)
        except Exception:
            pass

    def _on_websocket(self, ws) -> None:
        try:
            if not self.scope.in_scope(ws.url):
                return
            self.store.add_api("GET", ws.url, resource_type="websocket", source="network")
        except Exception:
            pass


async def drain_init_calls(page, store: EndpointStore, scope: ScopeGuard) -> None:
    """Read window.__recon.calls (from init_scripts.js) for call-site supplement.

    Most of these already appear via _on_request; this catches aborted/early
    calls and is deduped by the store. Safe to call repeatedly.
    """
    try:
        data = await page.evaluate(
            "() => (window.__recon && window.__recon.calls) ? window.__recon.calls : []"
        )
    except Exception:
        return
    for call in data or []:
        url = call.get("url")
        if not url:
            continue
        # resolve relative URLs against the page
        try:
            abs_url = await page.evaluate("(u) => new URL(u, location.href).href", url)
        except Exception:
            abs_url = url
        if not scope.in_scope(abs_url):
            continue
        rtype = "websocket" if call.get("type") == "websocket" else "xhr"
        store.add_api(
            call.get("method", "GET") or "GET",
            abs_url,
            resource_type=rtype,
            source="network",
        )


async def drain_routes(page, store: EndpointStore) -> list[str]:
    """Read window.__recon.routes (SPA route changes) into the store.

    Returns the list of newly-seen route paths (for the nav queue).
    """
    try:
        data = await page.evaluate(
            "() => (window.__recon && window.__recon.routes) ? window.__recon.routes : []"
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
        if not store.has_route(path):
            store.add_route(path, discovered_via=via)
            new_paths.append(path)
    return new_paths
