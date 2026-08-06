"""Safety-label regression tests."""

import pytest

from recon_agent.safety.guards import should_skip_interaction


@pytest.mark.parametrize(
    "label",
    ["Save", "Update profile", "Create", "Invite user", "Approve", "Upload", "Apply"],
)
def test_safe_mode_blocks_common_mutating_button_labels(label):
    assert should_skip_interaction(label, safe_mode=True) == (True, "destructive")


def test_aggressive_mode_still_allows_non_logout_mutating_labels():
    assert should_skip_interaction("Save", safe_mode=False) == (False, "")


@pytest.mark.parametrize(
    "label",
    ["Get Access", "Subscribe", "Start free trial", "Upgrade", "Mua ngay"],
)
def test_safe_mode_skips_commercial_lifecycle_actions(label):
    assert should_skip_interaction(label, safe_mode=True) == (True, "destructive")


def test_safe_mode_blocks_generic_submit_button_outside_a_form():
    assert should_skip_interaction("Submit a prompt", safe_mode=True) == (
        True,
        "destructive",
    )


@pytest.mark.parametrize("label", ["Refresh results", "Regenerate images"])
def test_safe_mode_blocks_refresh_actions(label):
    assert should_skip_interaction(label, safe_mode=True) == (True, "destructive")
