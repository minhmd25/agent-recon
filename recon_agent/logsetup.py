"""Centralized logging (the "show me what it's doing" feature).

One logger tree rooted at "recon_agent". Every module gets its child logger via
`get_logger(__name__)` and emits progress as it works; the orchestrator drives
phase banners. Output is a compact, human-readable stream to stderr:

    14:22:01 INFO  [crawl]   → visit https://app/x  (depth 1)
    14:22:01 INFO  [net]     + GET /api/v1/users/{id}  200
    14:22:02 INFO  [auth]    login OK as alice (session established)

Level is set once from config (`--verbose` => DEBUG, `--quiet` => WARNING). This
is separate from the report: the report is the durable artifact, the log is the
live narration.
"""

from __future__ import annotations

import logging
import sys

_ROOT = "recon_agent"
_CONFIGURED = False


class _CompactFormatter(logging.Formatter):
    """`HH:MM:SS LEVEL [area] message` — area is the logger's last name part."""

    def format(self, record: logging.LogRecord) -> str:
        area = record.name.split(".")[-1]
        ts = self.formatTime(record, "%H:%M:%S")
        return f"{ts} {record.levelname:<5} [{area:<7}] {record.getMessage()}"


def setup_logging(level: str = "info") -> None:
    """Configure the recon_agent logger tree once. Idempotent."""
    global _CONFIGURED
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    logger = logging.getLogger(_ROOT)
    logger.setLevel(lvl)
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_CompactFormatter())
        logger.addHandler(handler)
        logger.propagate = False  # don't double-log via the root logger
        _CONFIGURED = True
    else:
        for h in logger.handlers:
            h.setLevel(lvl)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger. `name` is usually __name__.

    A module path like 'recon_agent.browser.spa_nav' becomes a child whose
    display area is 'spa_nav'; non-package names are nested under the root.
    """
    if name.startswith(_ROOT):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT}.{name}")
