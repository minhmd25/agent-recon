"""UC3 — Endpoint extraction from JavaScript bundles.

Two passes (plan §6.6, §2):
  1. `regex_extract_endpoints` — cheap, deterministic, zero-token. Pulls path
     literals out of JS source. This handles the common case and runs on every
     bundle.
  2. `llm_extract_endpoints` — for minified / string-concatenated / template-
     literal bundles where the regex provably misses things. Only invoked on
     hard chunks, and a no-op when the client is disabled.

The regex pass is intentionally evidence-driven: request-call syntax is trusted
directly, while loose path literals are accepted only below namespaces learned
from runtime traffic. It does not assign meaning to route-segment spelling.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from .client import LLMClient

# A path "body" character class: what may follow the leading slash. We allow the
# usual URL path/template chars (letters, digits, _ - . ~ : @ { } %) plus more
# slashes for sub-paths. Deliberately excludes whitespace, quotes and most
# punctuation so a literal terminates cleanly.
_PATH_BODY = r"[A-Za-z0-9_\-./~:@%{}]*"
_ABS_BODY = r"[A-Za-z0-9_\-./~:@%{}?&=+#]*"
_REQUEST_TARGET = rf"(?:/{_PATH_BODY}|https?://{_ABS_BODY})"

# 1) Quoted string literals beginning with a slash: "..." '...' `...`.
#    Group 1 is the inner path (without the leading slash, captured separately).
_RE_QUOTED_PATH = re.compile(rf"""['"`](/{_PATH_BODY})['"`]""")

_RE_ABSOLUTE_URL = re.compile(rf"['\"`](https?://{_ABS_BODY})['\"`]", re.IGNORECASE)

_METHODS = "GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS"
_RE_XHR_OPEN = re.compile(
    rf"\.open\(\s*['\"](?P<method>{_METHODS})['\"]\s*,\s*"
    rf"['\"`](?P<path>{_REQUEST_TARGET})['\"`]",
    re.IGNORECASE,
)
_RE_METHOD_CALL = re.compile(
    rf"\b(?:[A-Za-z_$][\w$]*\s*\.\s*)+"
    rf"(?P<method>get|post|put|patch|delete|head|options)"
    rf"\s*\(\s*['\"`](?P<path>{_REQUEST_TARGET})['\"`]",
    re.IGNORECASE,
)
_RE_FETCH = re.compile(
    rf"\bfetch\s*\(\s*['\"`](?P<path>{_REQUEST_TARGET})['\"`]"
    r"(?P<options>\s*,\s*\{.{0,500}?\})?\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_RE_METHOD_OPTION = re.compile(
    rf"\bmethod\s*:\s*['\"](?P<method>{_METHODS})['\"]",
    re.IGNORECASE,
)

_RE_UNRESOLVED_REQUEST = re.compile(
    r"(?:\bfetch\s*\(\s*(?!['\"`])|"
    r"\bfetch\s*\(\s*['\"`][^'\"`]{1,160}['\"`]\s*\+|"
    r"\bfetch\s*\(\s*`[^`]{0,200}\$\{|"
    r"\.open\s*\(\s*['\"](?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)['\"]\s*,\s*(?!['\"`])|"
    r"\.(?:get|post|put|patch|delete|head|options)\s*\(\s*(?!['\"`]))",
    re.IGNORECASE,
)

_RE_STRONG_REQUEST_EVIDENCE = re.compile(
    r"(?:\bfetch\s*\(|"
    r"\.open\s*\(\s*['\"](?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)['\"]|"
    r"\b(?:axios|https?|api|client|request)[A-Za-z0-9_$]*\s*\.\s*"
    r"(?:get|post|put|patch|delete|head|options)\s*\()",
    re.IGNORECASE,
)

# Lowercased file extensions that mark a static asset path rather than an API
# endpoint — we drop these to keep the endpoint list signal-rich.
_ASSET_EXT = (
    ".js", ".mjs", ".cjs", ".css", ".map", ".png", ".jpg", ".jpeg", ".gif",
    ".svg", ".ico", ".webp", ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".html", ".htm", ".json", ".txt", ".xml", ".mp4", ".webm", ".mp3",
)

# Structurally empty paths are noise, not endpoints.
_NOISE_PATHS = frozenset({"/", "//"})


def _looks_like_asset(path: str) -> bool:
    """True for paths that point at a static file rather than an API route."""
    # Strip any template/query tail before checking the extension.
    head = path.split("?", 1)[0].split("#", 1)[0]
    return head.lower().endswith(_ASSET_EXT)


def _acceptable(path: str, *, allow_generic: bool = False) -> bool:
    """Filter out obvious non-endpoints from a candidate path literal."""
    if path in _NOISE_PATHS or len(path) < 2:
        return False
    # Must start with a single slash (absolute path), not a protocol-relative
    # "//host" URL — those are external and handled by scope, not here.
    if path.startswith("//"):
        return False
    # A path observed in request-call syntax may legitimately point at a JSON
    # or XML response. Loose literals need stronger filtering.
    if _looks_like_asset(path) and not allow_generic:
        return False
    # Reject pure-punctuation or regex-looking fragments (e.g. "/." , "/{}").
    if not any(c.isalnum() for c in path):
        return False
    return True


def _acceptable_target(value: str, *, allow_generic: bool = False) -> bool:
    if value.lower().startswith(("http://", "https://")):
        parts = urlsplit(value)
        if not parts.netloc or not parts.path:
            return False
        return allow_generic or not _looks_like_asset(value)
    return _acceptable(value, allow_generic=allow_generic)


def regex_extract_endpoints(
    js_text: str,
    *,
    learned_namespaces: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> list[str]:
    """Extract loose path literals under runtime-learned namespaces.

    A quoted path is weak evidence by itself, so an empty namespace set returns
    no candidates. Request-call syntax is handled separately by
    :func:`regex_extract_requests` and needs no namespace evidence.
    """
    if not js_text or not learned_namespaces:
        return []

    namespaces = tuple(
        sorted(
            {
                value.rstrip("/") or "/"
                for value in learned_namespaces
                if value.startswith("/")
            }
        )
    )
    if not namespaces:
        return []

    seen: set[str] = set()
    ordered: list[str] = []

    def _add(candidate: str) -> None:
        # Normalize accidental trailing punctuation after a quoted path.
        path = candidate.rstrip(".")
        in_learned_namespace = any(
            path == namespace or path.startswith(namespace + "/")
            for namespace in namespaces
        )
        if not in_learned_namespace or not _acceptable(path, allow_generic=True):
            return
        if path not in seen:
            seen.add(path)
            ordered.append(path)

    # Quotes provide the literal boundary; runtime evidence provides semantics.
    for match in _RE_QUOTED_PATH.finditer(js_text):
        _add(match.group(1))

    return ordered


def regex_extract_requests(
    js_text: str,
    *,
    learned_namespaces: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> list[tuple[str, str]]:
    """Infer method+path from common fetch/XHR/HTTP-client call shapes.

    This intentionally handles only high-confidence syntax. Generic path literals
    flow through :func:`regex_extract_endpoints` only after namespace learning.
    """
    if not js_text:
        return []
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    namespaces = tuple(
        value.rstrip("/") or "/"
        for value in learned_namespaces
        if value.startswith("/")
    )

    def has_namespace_evidence(value: str) -> bool:
        path = urlsplit(value).path
        return any(
            path == namespace or path.startswith(namespace + "/")
            for namespace in namespaces
        )

    def add(method: str, path: str) -> None:
        item = (method.upper(), path.rstrip("."))
        if _acceptable_target(item[1], allow_generic=True) and item not in seen:
            seen.add(item)
            found.append(item)

    for match in _RE_XHR_OPEN.finditer(js_text):
        add(match.group("method"), match.group("path"))

    # ``client.get(path)`` alone is ambiguous with routers and collections.
    # Accept arbitrary client variable names only after traffic/request evidence
    # has established that path namespace.
    for match in _RE_METHOD_CALL.finditer(js_text):
        if has_namespace_evidence(match.group("path")):
            add(match.group("method"), match.group("path"))

    for match in _RE_FETCH.finditer(js_text):
        options = match.group("options") or ""
        method_match = _RE_METHOD_OPTION.search(options)
        method = method_match.group("method") if method_match else "GET"
        add(method, match.group("path"))

    return found


def regex_extract_absolute_urls(js_text: str) -> list[str]:
    """Extract fully-qualified endpoint literals for explicitly scoped API hosts."""
    if not js_text:
        return []
    seen: set[str] = set()
    found: list[str] = []
    for match in _RE_ABSOLUTE_URL.finditer(js_text):
        value = match.group(1).rstrip(".")
        if _acceptable_target(value) and value not in seen:
            seen.add(value)
            found.append(value)
    return found


def has_unresolved_request_construction(js_text: str) -> bool:
    """Whether request syntax exists that literal regex extraction cannot resolve."""
    return bool(js_text and _RE_UNRESOLVED_REQUEST.search(js_text))


async def llm_extract_endpoints(js_chunk: str, client: LLMClient) -> list[str]:
    """LLM pass for hard/minified bundles the regex can't crack.

    Returns the model's extracted endpoint paths, or `[]` when the client is
    disabled / over budget / errors. Output is de-duplicated, order-preserving.
    """
    if not client.enabled:
        return []

    system = (
        "You extract only HTTP API request targets from JavaScript during an "
        "authorized recon scan. Reconstruct paths built by concatenation or "
        "template literals. For every result, copy a short exact source substring "
        "that proves the value is used by fetch/XHR/an HTTP client. Do not return "
        "UI routes, route tables, archive/file entries, static assets, or paths "
        "without exact request-call evidence."
    )
    user = f"JavaScript chunk:\n{js_chunk}"

    schema = {
        "type": "object",
        "properties": {
            "endpoints": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "method": {"type": "string"},
                        "evidence": {
                            "type": "string",
                            "description": "Exact substring copied from the chunk.",
                        },
                    },
                    "required": ["path", "method", "evidence"],
                    "additionalProperties": False,
                },
                "description": "API paths with exact request-call evidence.",
            }
        },
        "required": ["endpoints"],
    }

    result = await client.complete_json(system, user, schema, label="js_extract")
    if not result:
        return []
    raw = result.get("endpoints")
    if not isinstance(raw, list):
        return []

    # Dedup while preserving order; keep only non-empty strings.
    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        literal_segments = [
            segment for segment in path.split("/")
            if len(segment) >= 3 and not segment.startswith(":")
            and not (segment.startswith("{") and segment.endswith("}"))
        ]
        if (
            not evidence
            or len(evidence) > 500
            or evidence not in js_chunk
            or not _RE_STRONG_REQUEST_EVIDENCE.search(evidence)
            or not any(segment in evidence for segment in literal_segments)
        ):
            continue
        if path and _acceptable(path, allow_generic=True) and path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered
