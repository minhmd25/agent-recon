"""UC3 — Endpoint extraction from JavaScript bundles.

Two passes (plan §6.6, §2):
  1. `regex_extract_endpoints` — cheap, deterministic, zero-token. Pulls path
     literals out of JS source. This handles the common case and runs on every
     bundle.
  2. `llm_extract_endpoints` — for minified / string-concatenated / template-
     literal bundles where the regex provably misses things. Only invoked on
     hard chunks, and a no-op when the client is disabled.

The regex pass is intentionally conservative about what it accepts as a path so
it does not drown the report in noise (CSS selectors, dates, version strings),
while still catching the three shapes that matter: `/api/...`, `/v<N>/...`, and
absolute-path string literals.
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

# 2) Bare /api/... occurrences (also catches them inside template literals where
#    the surrounding quote is a backtick farther away).
#    The leading boundary (?<![A-Za-z0-9_]) ensures we only match at a real path
#    start, never a slash buried inside a longer path.
_RE_API = re.compile(rf"(?<![A-Za-z0-9_])(/api/{_PATH_BODY})")

# 3) Versioned API roots: /v1/... /v2/... etc. (one or more digits after v).
#    Same leading boundary — without it, "/v1/x" inside "/api/v1/x" would match
#    as a phantom duplicate of the real /api/v1/x endpoint.
_RE_VERSIONED = re.compile(rf"(?<![A-Za-z0-9_])(/v\d+/{_PATH_BODY})")
_RE_ABSOLUTE_URL = re.compile(rf"['\"`](https?://{_ABS_BODY})['\"`]", re.IGNORECASE)

_METHODS = "GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS"
_RE_XHR_OPEN = re.compile(
    rf"\.open\(\s*['\"](?P<method>{_METHODS})['\"]\s*,\s*"
    rf"['\"`](?P<path>{_REQUEST_TARGET})['\"`]",
    re.IGNORECASE,
)
_RE_METHOD_CALL = re.compile(
    rf"\b(?:axios|api|client|http)\s*\.\s*(?P<method>get|post|put|patch|delete|head|options)"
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

# Lowercased file extensions that mark a static asset path rather than an API
# endpoint — we drop these to keep the endpoint list signal-rich.
_ASSET_EXT = (
    ".js", ".mjs", ".cjs", ".css", ".map", ".png", ".jpg", ".jpeg", ".gif",
    ".svg", ".ico", ".webp", ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".html", ".htm", ".json", ".txt", ".xml", ".mp4", ".webm", ".mp3",
)

# Single-segment paths that are almost always noise, not endpoints.
_NOISE_PATHS = frozenset({"/", "//"})
_ENDPOINT_PREFIX_RE = re.compile(
    r"^/(?:api(?:/|$)|v\d+(?:/|$)|graphql(?:/|$)|gql(?:/|$)|rest(?:/|$)|"
    r"ajax(?:/|$)|rpc(?:/|$)|trpc(?:/|$)|\.well-known(?:/|$))",
    re.IGNORECASE,
)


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
    # API routes sometimes legitimately end in .json/.xml. Apply the asset
    # filter only to generic paths, not explicit API/versioned namespaces.
    if _looks_like_asset(path) and not path.lower().startswith(("/api/", "/v")):
        return False
    # Reject pure-punctuation or regex-looking fragments (e.g. "/." , "/{}").
    if not any(c.isalnum() for c in path):
        return False
    # A quoted path literal by itself is commonly a page route, schema string,
    # or vendor-library constant. Only endpoint-shaped namespaces are accepted
    # without request-call context. fetch/axios/XHR extraction passes
    # allow_generic=True because the call site itself is strong evidence.
    if not allow_generic and not _ENDPOINT_PREFIX_RE.match(path):
        return False
    return True


def _acceptable_target(value: str, *, allow_generic: bool = False) -> bool:
    if value.lower().startswith(("http://", "https://")):
        parts = urlsplit(value)
        if not parts.netloc or not parts.path:
            return False
        return not _looks_like_asset(value) or parts.path.lower().startswith(("/api/", "/v"))
    return _acceptable(value, allow_generic=allow_generic)


def regex_extract_endpoints(js_text: str) -> list[str]:
    """Cheap, deterministic extraction of absolute-path endpoints from JS.

    Matches three shapes — `/api/...`, `/v<N>/...`, and any absolute-path string
    literal — filters out static-asset paths and noise, de-duplicates while
    preserving first-seen order, and returns the resulting list.
    """
    if not js_text:
        return []

    seen: set[str] = set()
    ordered: list[str] = []

    def _add(candidate: str) -> None:
        # Normalise an accidental trailing punctuation (e.g. from "/api/x".)
        path = candidate.rstrip(".")
        if not _acceptable(path):
            return
        if path not in seen:
            seen.add(path)
            ordered.append(path)

    # Quoted path literals (most reliable; the quotes bound the path exactly).
    for match in _RE_QUOTED_PATH.finditer(js_text):
        _add(match.group(1))

    # Bare /api/... and /v<N>/... — catch these even when not nicely quoted
    # (concatenation, template literals, route tables built at runtime).
    for rex in (_RE_API, _RE_VERSIONED):
        for match in rex.finditer(js_text):
            _add(match.group(1))

    return ordered


def regex_extract_requests(js_text: str) -> list[tuple[str, str]]:
    """Infer method+path from common fetch/XHR/HTTP-client call shapes.

    This intentionally handles only high-confidence syntax. Generic path literals
    still flow through :func:`regex_extract_endpoints` as GET/unknown fallbacks.
    """
    if not js_text:
        return []
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(method: str, path: str) -> None:
        item = (method.upper(), path.rstrip("."))
        if _acceptable_target(item[1], allow_generic=True) and item not in seen:
            seen.add(item)
            found.append(item)

    for regex in (_RE_XHR_OPEN, _RE_METHOD_CALL):
        for match in regex.finditer(js_text):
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
        if _acceptable_target(value, allow_generic=True) and value not in seen:
            seen.add(value)
            found.append(value)
    return found


async def llm_extract_endpoints(js_chunk: str, client: LLMClient) -> list[str]:
    """LLM pass for hard/minified bundles the regex can't crack.

    Returns the model's extracted endpoint paths, or `[]` when the client is
    disabled / over budget / errors. Output is de-duplicated, order-preserving.
    """
    if not client.enabled:
        return []

    system = (
        "You extract API endpoint paths from a JavaScript bundle during an "
        "authorized recon scan. Reconstruct paths that are built by string "
        "concatenation, template literals, or minified route tables. Return "
        "absolute paths (starting with '/'); ignore static assets "
        "(.js/.css/images) and fully-qualified third-party URLs."
    )
    user = f"JavaScript chunk:\n{js_chunk}"

    schema = {
        "type": "object",
        "properties": {
            "endpoints": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Absolute API paths found in the chunk.",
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
        path = str(item).strip()
        if path and _acceptable(path) and path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered
