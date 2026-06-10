"""Tests for the endpoint classifier — index-based key mapping (offline)."""

import pytest

from recon_agent.agent.classifier import apply_rule_categories, classify_endpoints, rule_category
from recon_agent.store.models import ApiEndpoint


class _StubClient:
    """Minimal client that echoes a category per requested index.

    Mirrors the real client's contract: complete_json returns a dict matching
    the schema. Here it classifies index i as "cat{i}", proving the classifier
    maps indices back to the correct long URL keys.
    """

    enabled = True

    def budget_exceeded(self):
        return False

    async def complete_json(self, system, user, schema, label=""):
        # Parse the "i: ..." lines back out of the prompt to know how many.
        indices = []
        for line in user.splitlines():
            head = line.split(":", 1)[0].strip()
            if head.isdigit():
                indices.append(int(head))
        return {"classes": [{"i": i, "category": f"cat{i}"} for i in indices]}


@pytest.mark.asyncio
async def test_index_mapping_back_to_long_keys():
    eps = [
        ApiEndpoint("GET", "http://h/api/v1/dashboard/stats"),
        ApiEndpoint("POST", "http://h/api/v1/users/invite"),
        ApiEndpoint("GET", "http://h/api/v1/search"),
    ]
    mapping = await classify_endpoints(eps, _StubClient())
    # Every endpoint's full key got a category (no truncation/echo mismatch).
    assert mapping[eps[0].key()] == "cat0"
    assert mapping[eps[1].key()] == "cat1"
    assert mapping[eps[2].key()] == "cat2"
    assert len(mapping) == 3


@pytest.mark.asyncio
async def test_disabled_client_returns_empty():
    class _Off:
        enabled = False

        def budget_exceeded(self):
            return False

        async def complete_json(self, *a, **k):
            return None

    eps = [ApiEndpoint("GET", "http://h/api/x")]
    assert await classify_endpoints(eps, _Off()) == {}


@pytest.mark.asyncio
async def test_empty_endpoints_no_call():
    assert await classify_endpoints([], _StubClient()) == {}


def test_rule_category_covers_moodle_lms_endpoints():
    cases = [
        (ApiEndpoint("GET", "https://h/login/index.php"), "auth"),
        (ApiEndpoint("GET", "https://h/admin/roles/check.php"), "admin"),
        (ApiEndpoint("GET", "https://h/user/profile.php"), "user"),
        (ApiEndpoint("GET", "https://h/course/view.php"), "learning"),
        (ApiEndpoint("GET", "https://h/local/module/vnr/report/export_report.php"), "reporting"),
        (ApiEndpoint("POST", "https://h/api/vnr/course/coursemanagement/handle-action"), "state-changing"),
        (ApiEndpoint("GET", "https://h/pluginfile.php"), "file"),
        (ApiEndpoint("GET", "https://h/theme/moove/js/app.js"), "static"),
        (ApiEndpoint("GET", "https://h/api/local/ai/chatbot/conversation"), "messaging-ai"),
    ]
    for endpoint, expected in cases:
        assert rule_category(endpoint) == expected


def test_apply_rule_categories_preserves_existing_categories():
    existing = ApiEndpoint("GET", "https://h/course/view.php", category="custom")
    fresh = ApiEndpoint("GET", "https://h/report/export.php")

    assert apply_rule_categories([existing, fresh]) == 1
    assert existing.category == "custom"
    assert fresh.category == "reporting"
