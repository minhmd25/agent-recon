"""Vocabulary-free interaction-policy regressions."""

from recon_agent.safety.guards import InteractionPolicy, should_skip_interaction


def test_safe_mode_observes_unclassified_controls_without_clicking():
    assert should_skip_interaction("任何文案", safe_mode=True) == (
        True,
        "unclassified-control",
    )


def test_dom_semantics_allow_non_mutating_control_in_safe_mode():
    assert should_skip_interaction(
        "任何文案",
        safe_mode=True,
        structurally_non_mutating=True,
    ) == (False, "")


def test_application_vocabulary_is_optional_policy():
    policy = InteractionPolicy(
        safe_mode=True,
        allow_patterns=(),
        deny_patterns=(),
        always_deny_patterns=(),
    )
    configured = should_skip_interaction(
        "操作 ゾルグ",
        safe_mode=True,
        deny_patterns=[r"ゾルグ"],
    )

    assert policy.decide("操作 ゾルグ") == (True, "unclassified-control")
    assert configured == (True, "policy-deny")


def test_allow_policy_can_opt_in_unknown_control():
    assert should_skip_interaction(
        "探索する",
        safe_mode=True,
        allow_patterns=[r"探索"],
    ) == (False, "")


def test_always_deny_policy_applies_in_aggressive_mode():
    assert should_skip_interaction(
        "session-end",
        safe_mode=False,
        always_deny_patterns=[r"session-end"],
    ) == (True, "policy-always-deny")


def test_aggressive_mode_allows_unclassified_control_by_default():
    assert should_skip_interaction("anything", safe_mode=False) == (False, "")
