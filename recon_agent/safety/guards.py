"""Destructive-action guards (plan §5.2).

In experimental (aggressive) mode the crawler clicks and submits *everything*
to surface hidden endpoints. Exactly one guard stays on regardless of mode:

  - LOGOUT_RE — clicking a logout control kills the authenticated session and
    the rest of the crawl dies with it. This is functional self-protection, not
    ethics, so it is ALWAYS enforced.

The full destructive deny-list (DENY_RE) only activates under ``--safe-mode``
(SafetyConfig.safe_mode); when on, matching actions are skipped and logged as
"skipped: destructive". Both lists include Vietnamese terms because the primary
targets are Vietnamese-language apps.
"""

from __future__ import annotations

import re

# Always-on: logout / sign-out controls in EN + VI. \s? tolerates "log out" /
# "logout" / "sign out" spelling variants; \b keeps "flotation" etc. from matching.
LOGOUT_RE: re.Pattern = re.compile(
    r"\b(logout|log\s?out|sign\s?out|đăng\s?xuất|thoát)\b",
    re.IGNORECASE,
)

# Full mutating/destructive deny-list — only consulted in safe_mode. Besides
# irreversible actions, include common CRUD/workflow verbs: a button labelled
# merely "Save" or "Invite" is still unsafe to click during a read-only run.
DENY_RE: re.Pattern = re.compile(
    r"\b("
    r"delete|remove|destroy|drop|wipe|reset|refresh|regenerate|"
    r"deactivate|close\s+account|pay|checkout|purchase|"
    r"subscribe|upgrade|start\s+(?:free\s+)?trial|get\s+access|"
    r"buy\s+now|order\s+now|place\s+order|donate|"
    r"confirm|unsubscribe|send|publish|submit(?:\s+order)?|"
    r"save|update|create|invite|approve|upload|apply|"
    r"add|edit|archive|ban|enable|disable|accept|reject|"
    r"xóa|hủy|thanh\s?toán|đăng\s?ký|nâng\s?cấp|mua\s+ngay|"
    r"dùng\s+thử|gửi|xác\s?nhận|"
    r"lưu|cập\s?nhật|tạo|mời|phê\s?duyệt|tải\s?lên|áp\s?dụng|"
    r"thêm|sửa|lưu\s?trữ|chấp\s?nhận|từ\s?chối"
    r")\b",
    re.IGNORECASE,
)


def is_logout(text: str) -> bool:
    """True if `text` looks like a logout / sign-out control."""
    if not text:
        return False
    return LOGOUT_RE.search(text) is not None


def is_destructive(text: str) -> bool:
    """True if `text` matches the destructive deny-list (logout not included)."""
    if not text:
        return False
    return DENY_RE.search(text) is not None


def should_skip_interaction(text: str, safe_mode: bool) -> tuple[bool, str]:
    """Decide whether to skip an interaction and why.

    Precedence (logout always wins, even in aggressive mode):
      - (True, "logout")       if `text` is a logout control.
      - (True, "destructive")  if safe_mode AND `text` is destructive.
      - (False, "")            otherwise (interact + record what we did).
    """
    if is_logout(text):
        return True, "logout"
    if safe_mode and is_destructive(text):
        return True, "destructive"
    return False, ""
