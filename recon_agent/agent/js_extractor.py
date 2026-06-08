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

from .client import LLMClient

# A path "body" character class: what may follow the leading slash. We allow the
# usual URL path/template chars (letters, digits, _ - . ~ : @ { } %) plus more
# slashes for sub-paths. Deliberately excludes whitespace, quotes and most
# punctuation so a literal terminates cleanly.
_PATH_BODY = r"[A-Za-z0-9_\-./~:@%{}]*"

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

# Lowercased file extensions that mark a static asset path rather than an API
# endpoint — we drop these to keep the endpoint list signal-rich.
_ASSET_EXT = (
    ".js", ".mjs", ".cjs", ".css", ".map", ".png", ".jpg", ".jpeg", ".gif",
    ".svg", ".ico", ".webp", ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".html", ".htm", ".json", ".txt", ".xml", ".mp4", ".webm", ".mp3",
)

# Single-segment paths that are almost always noise, not endpoints.
_NOISE_PATHS = frozenset({"/", "//"})


def _looks_like_asset(path: str) -> bool:
    """True for paths that point at a static file rather than an API route."""
    # Strip any template/query tail before checking the extension.
    head = path.split("?", 1)[0].split("#", 1)[0]
    return head.lower().endswith(_ASSET_EXT)


def _acceptable(path: str) -> bool:
    """Filter out obvious non-endpoints from a candidate path literal."""
    if path in _NOISE_PATHS or len(path) < 2:
        return False
    # Must start with a single slash (absolute path), not a protocol-relative
    # "//host" URL — those are external and handled by scope, not here.
    if path.startswith("//"):
        return False
    if _looks_like_asset(path):
        return False
    # Reject pure-punctuation or regex-looking fragments (e.g. "/." , "/{}").
    if not any(c.isalnum() for c in path):
        return False
    return True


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
        if path and path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered
