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

# Full destructive deny-list — only consulted in safe_mode. Mirrors plan §5.2:
# delete/remove/destroy/reset, account closure, payment/checkout, confirm/send/
# publish, unsubscribe, plus the Vietnamese equivalents (xóa/hủy/thanh toán/
# gửi/xác nhận).
DENY_RE: re.Pattern = re.compile(
    r"\b("
    r"delete|remove|destroy|drop|wipe|reset|"
    r"deactivate|activate|enable|disable|close\s+account|pay|checkout|purchase|"
    r"confirm|unsubscribe|send|publish|submit\s+order|"
    r"register|save|edit|add|create|update|approve|reject|assign|"
    r"import|upload|purge|config|role|permission|brickfield|handle-action|"
    r"xóa|xoa|hủy|huy|thanh\s?toán|gửi|gui|xác\s?nhận|xac\s?nhan|"
    r"kích\s?hoạt|kich\s?hoat|lưu|luu|thêm|them|duyệt|duyet|gán|gan|"
    r"cấu\s?hình|cau\s?hinh"
    r")\b",
    re.IGNORECASE,
)

SENSITIVE_PATH_RE: re.Pattern = re.compile(
    r"(/admin/|/roles?/|/question/|/coursemanagement/|/user/edit|"
    r"/repository/|/draftfiles?|brickfield|purge|activation|registration|handle-action)",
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


def is_sensitive_target(text: str) -> bool:
    """True if `text` contains a URL/path that is too risky for safe-mode clicks."""
    if not text:
        return False
    return SENSITIVE_PATH_RE.search(text) is not None


def should_skip_interaction(text: str, safe_mode: bool) -> tuple[bool, str]:
    """Decide whether to skip an interaction and why.

    Precedence (logout always wins, even in aggressive mode):
      - (True, "logout")       if `text` is a logout control.
      - (True, "destructive")  if safe_mode AND `text` is destructive.
      - (False, "")            otherwise (interact + record what we did).
    """
    if is_logout(text):
        return True, "logout"
    if safe_mode and is_sensitive_target(text):
        return True, "safe-mode: sensitive target"
    if safe_mode and is_destructive(text):
        return True, "safe-mode: destructive"
    return False, ""
