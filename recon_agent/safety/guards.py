"""Interaction policy for public browser navigation.

The crawler core trusts browser semantics (for example a tab/disclosure or a
dialog close control). The default session-ending guard applies in every mode;
application-specific rules belong in configuration.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_SESSION_END = re.compile(
    r"\b(?:log\s*[-_]?\s*out|sign\s*[-_]?\s*out|đăng\s*[-_]?\s*xuất)\b",
    re.IGNORECASE,
)


def _compile(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


@dataclass(frozen=True)
class InteractionPolicy:
    safe_mode: bool
    click_unclassified_controls: bool = False
    allow_patterns: tuple[re.Pattern[str], ...] = ()
    deny_patterns: tuple[re.Pattern[str], ...] = ()
    always_deny_patterns: tuple[re.Pattern[str], ...] = ()

    @classmethod
    def from_config(cls, safety, policy) -> InteractionPolicy:
        return cls(
            safe_mode=bool(safety.safe_mode),
            click_unclassified_controls=bool(
                safety.click_unclassified_controls
            ),
            allow_patterns=_compile(policy.interaction_allow_patterns),
            deny_patterns=_compile(policy.interaction_deny_patterns),
            always_deny_patterns=_compile(
                policy.interaction_always_deny_patterns
            ),
        )

    @staticmethod
    def _matches(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
        return any(pattern.search(text) for pattern in patterns)

    def decide(
        self,
        text: str,
        *,
        structurally_non_mutating: bool = False,
    ) -> tuple[bool, str]:
        """Return ``(skip, reason)`` for a browser control."""
        value = text or ""
        if self._matches(self.always_deny_patterns, value):
            return True, "policy-always-deny"
        if _SESSION_END.search(value):
            return True, "session-ending-action"
        if not self.safe_mode:
            return False, ""
        if self._matches(self.deny_patterns, value):
            return True, "policy-deny"
        if self._matches(self.allow_patterns, value):
            return False, ""
        if structurally_non_mutating or self.click_unclassified_controls:
            return False, ""
        return True, "unclassified-control"

    def deny_reason(self, text: str) -> str:
        """Return only an explicit configured denial, if any."""
        value = text or ""
        if self._matches(self.always_deny_patterns, value):
            return "policy-always-deny"
        if self.safe_mode and self._matches(self.deny_patterns, value):
            return "policy-deny"
        return ""


def should_skip_interaction(
    text: str,
    safe_mode: bool,
    *,
    structurally_non_mutating: bool = False,
    click_unclassified_controls: bool = False,
    allow_patterns: Iterable[str] = (),
    deny_patterns: Iterable[str] = (),
    always_deny_patterns: Iterable[str] = (),
) -> tuple[bool, str]:
    """Compatibility helper for callers that do not retain a policy object."""
    return InteractionPolicy(
        safe_mode=safe_mode,
        click_unclassified_controls=click_unclassified_controls,
        allow_patterns=_compile(allow_patterns),
        deny_patterns=_compile(deny_patterns),
        always_deny_patterns=_compile(always_deny_patterns),
    ).decide(
        text,
        structurally_non_mutating=structurally_non_mutating,
    )
