"""Batch-aware URL-family detection for crawl convergence.

The normal endpoint store templates obvious ids and leaf slugs. Crawl queues
need a stronger, deliberately lossy notion of family: a site can expose hundreds
of pages such as ``/models/<slug>/providers`` where the variable is not the leaf.
This module learns those positions from sibling URLs while preserving common
literal route names such as ``recommend`` and ``settings``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from urllib.parse import parse_qsl, urlsplit

_STABLE_ROUTE_SEGMENTS = frozenset(
    {
        "about", "admin", "api", "arena", "articles", "auth", "careers",
        "changelog", "compare", "contact", "dashboard", "data", "docs",
        "evaluations", "explore", "faq", "home", "image", "leaderboard",
        "leaderboards", "login", "manage", "methodology", "models", "music",
        "new", "open-source", "pricing", "profile", "providers", "recommend",
        "register", "search", "services", "settings", "speech", "trends",
        "users", "video",
    }
)
_ID_RE = re.compile(r"^\d+$")
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HASH_RE = re.compile(r"^[0-9a-f]{16,}$", re.I)


class UrlFamilyTracker:
    """Learn high-cardinality path positions and produce stable family keys."""

    def __init__(self, threshold: int = 12):
        self.threshold = max(2, threshold)
        self._context_values: dict[tuple, set[str]] = defaultdict(set)
        self._variable_contexts: set[tuple] = set()

    @staticmethod
    def _segments(url: str) -> tuple[str, ...]:
        return tuple(part for part in urlsplit(url).path.split("/") if part)

    @staticmethod
    def _context(segments: tuple[str, ...], position: int) -> tuple:
        return (len(segments), position, segments[:position], segments[position + 1 :])

    def observe(self, urls: list[str] | tuple[str, ...]) -> None:
        """Learn sibling cardinality from a complete discovery batch."""
        for url in urls:
            segments = self._segments(url)
            for position, segment in enumerate(segments):
                context = self._context(segments, position)
                values = self._context_values[context]
                values.add(segment)
                if len(values) >= self.threshold:
                    self._variable_contexts.add(context)

    def shape(self, url: str) -> tuple:
        """Return a hashable host/path/query-key family key."""
        parts = urlsplit(url)
        segments = self._segments(url)
        shaped: list[str] = []
        for position, segment in enumerate(segments):
            lowered = segment.lower()
            context = self._context(segments, position)
            if _DATE_RE.fullmatch(segment):
                shaped.append("{date}")
            elif _UUID_RE.fullmatch(segment):
                shaped.append("{uuid}")
            elif _ID_RE.fullmatch(segment):
                shaped.append("{id}")
            elif _HASH_RE.fullmatch(segment):
                shaped.append("{hash}")
            elif context in self._variable_contexts and lowered not in _STABLE_ROUTE_SEGMENTS:
                shaped.append("{slug}")
            else:
                shaped.append(lowered)
        query_keys = tuple(sorted({key for key, _ in parse_qsl(parts.query)}))
        return (parts.netloc.lower(), tuple(shaped), query_keys)


def sample_url_families(
    urls: list[str], *, total_limit: int, per_family: int, threshold: int
) -> list[str]:
    """Round-robin URL families so one large family cannot monopolize crawl."""
    if total_limit <= 0 or per_family <= 0:
        return []
    tracker = UrlFamilyTracker(threshold)
    tracker.observe(urls)
    buckets: dict[tuple, list[str]] = {}
    for url in urls:
        buckets.setdefault(tracker.shape(url), []).append(url)

    selected: list[str] = []
    for index in range(per_family):
        for bucket in buckets.values():
            if len(selected) >= total_limit:
                return selected
            if index < len(bucket):
                selected.append(bucket[index])
    return selected
