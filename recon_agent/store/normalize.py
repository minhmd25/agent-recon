"""URL normalization + path-segment templating (plan §7).

The hard core of crawl convergence. Two jobs:

  1. template_path() — collapse variable path segments (ids, uuids, dates, hashes,
     high-cardinality slugs) into placeholders so /user/1 and /user/2 dedup to one.
  2. normalize_url() — full URL normalization: scheme/host, path templating,
     query-key canonicalization, fragment handling (kept for hash-routing SPAs).

Plus trap detectors: static assets (deprioritize) and repeating segments (cut).
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_RE_ALL_DIGITS = re.compile(r"^\d+$")
_RE_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_RE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_HEX_HASH = re.compile(r"^[0-9a-f]{16,}$", re.I)

_STATIC_EXT = (
    ".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".woff", ".woff2", ".ttf", ".eot", ".otf", ".map", ".mp4", ".webm",
    ".mp3", ".pdf", ".zip", ".gz", ".asc", ".pgp", ".gpg", ".pem",
    ".crt", ".cer", ".der", ".p12", ".pfx", ".apk", ".dmg", ".exe",
    ".msi", ".deb", ".rpm", ".torrent", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx",
)

_TRACKING_QUERY_KEYS = frozenset(
    {
        "from", "source", "ref", "referrer", "referral", "campaign",
        "gclid", "fbclid", "msclkid", "mc_cid", "mc_eid",
    }
)


def _is_tracking_query_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _TRACKING_QUERY_KEYS or lowered.startswith("utm_")


def _template_segment(seg: str, position: int, sibling_counts: dict[int, int] | None,
                      max_distinct: int, min_slug_position: int,
                      is_leaf: bool) -> str:
    """Map one path segment to a placeholder, or keep it literal."""
    if not seg:
        return seg
    if _RE_DATE.match(seg):
        return "{date}"
    if _RE_UUID.match(seg):
        return "{uuid}"
    if _RE_ALL_DIGITS.match(seg):
        return "{id}"
    if _RE_HEX_HASH.match(seg):
        return "{hash}"
    # High-cardinality slug: many distinct sibling values at this position means
    # the segment is really a parameter (article slugs, usernames, ...).
    #
    # Two guards prevent over-collapsing:
    #   1. Never collapse the top-level segment (position < min_slug_position):
    #      the first path segment is virtually always a route name (api, admin),
    #      never a parameter — collapsing it merges unrelated APIs.
    #   2. Only collapse a LEAF segment. An intermediate segment with many
    #      distinct values is a NAMESPACE (/api/v1/dashboard/.., /api/v1/users/..),
    #      not a parameter. Real slug params are terminal (/posts/{slug}); the
    #      cardinality there is genuine fan-out, whereas a busy namespace just has
    #      many sibling resources, each with their own sub-paths.
    if sibling_counts is not None and position >= min_slug_position and is_leaf:
        count = sibling_counts.get(position)
        if count is not None and count >= max_distinct:
            return "{slug}"
    return seg


def template_path(
    path: str,
    sibling_counts: dict[int, int] | None = None,
    max_distinct: int = 12,
) -> str:
    """Collapse variable path segments to placeholders.

    `sibling_counts` maps a 0-based segment index -> number of distinct values
    seen at that index across the crawl. When a position exceeds `max_distinct`
    it is treated as a slug parameter. Without it, only structural rules apply.
    """
    if not path or path == "/":
        return "/"
    leading = path.startswith("/")
    segments = path.split("/")
    # Position is the RAW split index (leading '' for an absolute path is index 0,
    # so /post/x has 'x' at index 2). The store computes sibling_counts the same
    # way, by path.split('/'), so the indices line up.
    # The first non-empty segment is a route name, never a slug parameter — find
    # its index so _template_segment can protect everything at or before it.
    first_real = next((i for i, s in enumerate(segments) if s != ""), 0)
    min_slug_position = first_real + 1
    # API namespaces commonly have many literal resource siblings
    # (/api/users, /api/events, /api/orders). They are distinct endpoints, not
    # high-cardinality content slugs. Protect the resource segment while still
    # allowing deeper values such as /api/posts/<article-slug> to collapse.
    first_value = segments[first_real].lower() if first_real < len(segments) else ""
    if first_value in {"api", "rest", "ajax", "graphql"} or re.fullmatch(
        r"v\d+", first_value
    ):
        min_slug_position = first_real + 2
        version_position = first_real + 1
        if (
            first_value == "api"
            and version_position < len(segments)
            and re.fullmatch(r"v\d+", segments[version_position].lower())
        ):
            min_slug_position = first_real + 3
    last_real = max((i for i, s in enumerate(segments) if s != ""), default=-1)
    out: list[str] = []
    for position, seg in enumerate(segments):
        if seg == "":
            out.append(seg)
            continue
        out.append(
            _template_segment(
                seg, position, sibling_counts, max_distinct, min_slug_position,
                is_leaf=(position == last_real),
            )
        )
    result = "/".join(out)
    if leading and not result.startswith("/"):
        result = "/" + result
    # collapse trailing slash (but keep root "/")
    if len(result) > 1:
        result = result.rstrip("/")
    return result or "/"


def is_static_asset(url: str) -> bool:
    """True for static resources we want to record but not crawl into."""
    path = urlparse(url).path.lower()
    return path.endswith(_STATIC_EXT)


def has_repeating_segments(path: str, min_repeats: int = 3) -> bool:
    """Detect crawl traps like /a/b/a/b/a/b or /shop/shop/shop."""
    segs = [s for s in path.split("/") if s]
    if len(segs) < min_repeats:
        return False
    # consecutive identical segments
    run = 1
    for i in range(1, len(segs)):
        run = run + 1 if segs[i] == segs[i - 1] else 1
        if run >= min_repeats:
            return True
    # repeating 2-grams (a/b/a/b/a/b)
    for size in (2, 3):
        if len(segs) >= size * min_repeats:
            unit = segs[:size]
            if all(segs[i % size] == unit[i % size] for i in range(size * min_repeats)):
                return True
    return False


def normalize_url(
    url: str,
    spa_hash_routing: bool = False,
    drop_query_values: bool = False,
    sibling_counts: dict[int, int] | None = None,
    max_distinct: int = 12,
    drop_tracking_params: bool = False,
) -> str:
    """Canonicalize a URL for dedup.

    - templates path segments
    - sorts query keys (optionally drops values, keeping only key presence)
    - drops fragment, EXCEPT hash-routing SPAs where the fragment is the route
    - collapses trailing slash
    """
    parsed = urlparse(url)

    templated_path = template_path(
        parsed.path, sibling_counts=sibling_counts, max_distinct=max_distinct
    )

    # query: sort keys; optionally blank the values
    if parsed.query:
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        if drop_tracking_params:
            pairs = [
                (key, value)
                for key, value in pairs
                if not _is_tracking_query_key(key)
            ]
        if drop_query_values:
            pairs = [(k, "") for k, _ in pairs]
        pairs.sort(key=lambda kv: kv[0])
        query = urlencode(pairs)
    else:
        query = ""

    # Fragment handling. In crawl mode every non-empty fragment is preserved:
    # routers commonly use #users and #!users in addition to #/users. Ordinary
    # endpoint normalization leaves spa_hash_routing=False and still drops it.
    fragment = ""
    if spa_hash_routing and parsed.fragment:
        raw_fragment = parsed.fragment
        bang = "!" if raw_fragment.startswith("!") else ""
        route_fragment = raw_fragment[1:] if bang else raw_fragment
        had_leading_slash = route_fragment.startswith("/")
        route_path = route_fragment if had_leading_slash else "/" + route_fragment
        templated_fragment = template_path(
            route_path, sibling_counts=sibling_counts, max_distinct=max_distinct
        )
        if not had_leading_slash:
            templated_fragment = templated_fragment.lstrip("/")
        fragment = bang + templated_fragment

    rebuilt = urlunparse(
        (parsed.scheme, parsed.netloc, templated_path, "", query, fragment)
    )
    return rebuilt
