"""Queue hygiene and form-submit guard behavior."""

from __future__ import annotations

import pytest

from recon_agent.browser.spa_nav import SpaNavigator
from recon_agent.config import ReconConfig
from recon_agent.orchestrator import ReconOrchestrator
from recon_agent.safety.guards import should_skip_interaction
from recon_agent.safety.rate_limit import RateLimiter
from recon_agent.store.endpoint_store import EndpointStore
from recon_agent.store.models import FormSpec


class _Scope:
    def in_scope(self, url: str) -> bool:
        return "example.test" in url


class _Engine:
    scope = _Scope()
    page = None


def _navigator(tmp_path) -> SpaNavigator:
    return SpaNavigator(
        _Engine(),
        EndpointStore(),
        ReconConfig(target_url="https://example.test/", output_dir=str(tmp_path)),
        RateLimiter(None),
    )


def test_navigation_candidate_filters_session_chrome_and_anchors(tmp_path):
    nav = _navigator(tmp_path)
    base = "https://example.test/"

    rejected = {
        "https://example.test/login/logout.php?sesskey=abc": "logout",
        "https://example.test/course/switchrole.php?id=1": "switchrole",
        "https://example.test/my/index.php?lang=en": "language_toggle",
        "https://example.test/my/index.php?sesskey=abc&bui_deleteid=1": "session_action",
        "#maincontent": "hash_anchor",
        "mailto:test@example.test": "unsupported_scheme",
        "https://outside.test/app": "out_of_scope",
    }
    for href, reason in rejected.items():
        full, actual = nav._navigation_candidate(href, base)
        assert full is None
        assert actual == reason

    full, reason = nav._navigation_candidate("#/dashboard", base)
    assert full == "#/dashboard"
    assert reason == ""

    full, reason = nav._navigation_candidate(
        "https://example.test/admin/search.php?nodesettingspage=system#linkroot",
        base,
    )
    assert full == "https://example.test/admin/search.php?nodesettingspage=system"
    assert reason == ""


def test_sidebar_links_are_prioritized_before_chrome_links():
    links = [
        {"href": "https://example.test/user/profile.php", "location": "chrome"},
        {"href": "https://example.test/calendar/view.php?view=month", "location": "sidebar"},
        {"href": "https://example.test/content.php", "location": "content"},
        {"href": "https://example.test/login/logout.php", "location": "sidebar"},
    ]

    ordered = sorted(links, key=SpaNavigator._link_priority)

    assert ordered[0]["href"].endswith("/calendar/view.php?view=month")
    assert ordered[-1]["href"].endswith("/login/logout.php")


def test_safe_mode_guard_blocks_sensitive_labels_and_targets():
    blocked = [
        "Kích hoạt Brickfield",
        "activate plugin",
        "save role permission",
        "https://example.test/admin/tool/brickfield/registration.php",
        "https://example.test/api/vnr/course/coursemanagement/handle-action",
        "https://example.test/question/edit.php",
    ]
    for text in blocked:
        skip, reason = should_skip_interaction(text, safe_mode=True)
        assert skip is True
        assert reason.startswith("safe-mode:")

    assert should_skip_interaction("Kích hoạt Brickfield", safe_mode=False) == (False, "")


def test_form_guard_skips_destructive_and_overlarge_forms():
    destructive = FormSpec(
        action="https://example.test/question/edit.php?deleteall=1",
        method="post",
        fields=[{"name": "questioncode", "type": "text"}],
    )
    large = FormSpec(
        action="https://example.test/report/search.php",
        method="get",
        fields=[{"name": f"field{i}", "type": "text"} for i in range(20)],
    )
    read_filter_a = FormSpec(
        action="https://example.test/page-a",
        method="get",
        fields=[{"name": "q", "type": "search"}, {"name": "page", "type": "hidden"}],
    )
    read_filter_b = FormSpec(
        action="https://example.test/page-b",
        method="get",
        fields=[{"name": "q", "type": "search"}, {"name": "page", "type": "hidden"}],
    )

    assert ReconOrchestrator._is_destructive_form(destructive) is True
    assert ReconOrchestrator._fillable_field_count(large) == 20
    assert ReconOrchestrator._form_attempt_key(read_filter_a) == (
        ReconOrchestrator._form_attempt_key(read_filter_b)
    )


async def _noop_submit(form, values):
    raise AssertionError("safe-mode should not submit forms by default")


@pytest.mark.asyncio
async def test_safe_mode_does_not_submit_get_forms_by_default(tmp_path, monkeypatch):
    config = ReconConfig(target_url="https://example.test/", output_dir=str(tmp_path))
    config.safety.safe_mode = True
    config.safety.safe_submit_get_forms = False
    orch = ReconOrchestrator(config)
    monkeypatch.setattr(orch, "_submit_form", _noop_submit)

    form = FormSpec(
        action="https://example.test/search.php",
        method="get",
        fields=[{"name": "q", "type": "search"}],
    )

    await orch._handle_form(form)

    assert form.submitted is False
    assert form.skip_reason == "safe-mode: form submission disabled"


class TestClickDedup:
    """Nav-button dedup must survive per-render id churn (Moodle/YUI)."""

    def test_volatile_ids_collapse_to_same_key(self):
        # same notification bell on two pages -> different ids, same label
        a = {"text": "", "aria": "Hiển thị thông báo", "location": "nav",
             "selector": "#drop-down-6a2809e7af8426a2809e778be817"}
        b = {"text": "", "aria": "Hiển thị thông báo", "location": "nav",
             "selector": "#drop-down-6a280a0d8cdf16a280a0ae3edd12"}
        assert SpaNavigator._click_dedup_key(a) == SpaNavigator._click_dedup_key(b)

    def test_label_distinguishes_distinct_controls(self):
        a = {"text": "Lưu layout", "location": "content", "selector": "#gridstack_save"}
        b = {"text": "Dùng dashboard mặc định", "location": "content",
             "selector": "#gridstack_reset"}
        assert SpaNavigator._click_dedup_key(a) != SpaNavigator._click_dedup_key(b)

    def test_normalize_selector_strips_hash_and_numeric_suffix(self):
        ns = SpaNavigator._normalize_selector
        assert ns("#action-menu-toggle-3") == ns("#action-menu-toggle-1")
        assert ns("#drop-down-6a2809e7af8426a2809e778be817") == ns(
            "#drop-down-6a280a0d8cdf16a280a0ae3edd12"
        )

    def test_unlabelled_nav_and_content_stay_distinct(self):
        # no label -> fall back to selector, and location keeps nav vs content apart
        nav = {"text": "", "location": "nav", "selector": "#x-12ab34cd56ef"}
        content = {"text": "", "location": "content", "selector": "#x-99ff88ee77dd"}
        assert SpaNavigator._click_dedup_key(nav) != SpaNavigator._click_dedup_key(content)
