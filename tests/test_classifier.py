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
async def test_index_mapping_tolerates_index_aliases():
    """A weaker model may echo the index as 'index' or 'idx' instead of 'i';
    the mapper accepts those aliases rather than zeroing the whole batch."""
    class _AliasClient:
        enabled = True

        def budget_exceeded(self):
            return False

        async def complete_json(self, system, user, schema, label=""):
            return {"classes": [
                {"index": 0, "category": "auth"},   # alias 'index'
                {"idx": 1, "category": "admin"},    # alias 'idx'
                {"i": 2, "category": "user"},       # canonical 'i'
            ]}

    eps = [
        ApiEndpoint("GET", "http://h/login"),
        ApiEndpoint("GET", "http://h/admin/x"),
        ApiEndpoint("GET", "http://h/user/y"),
    ]
    mapping = await classify_endpoints(eps, _AliasClient())
    assert mapping[eps[0].key()] == "auth"
    assert mapping[eps[1].key()] == "admin"
    assert mapping[eps[2].key()] == "user"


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


def test_rule_category_neutral_labels_on_moodle():
    """Neutral taxonomy applied to the (Moodle) target it was tuned against."""
    cases = [
        (ApiEndpoint("GET", "https://h/login/index.php"), "auth"),
        (ApiEndpoint("GET", "https://h/admin/roles/check.php"), "admin"),
        (ApiEndpoint("GET", "https://h/user/profile.php"), "user"),
        # domain resources collapse into the neutral `content` bucket (was
        # learning/reporting/search) — orthogonal to the verb, so a mutating
        # "handle-action" is still `content` (mutation lives on side_effect).
        (ApiEndpoint("GET", "https://h/course/view.php"), "content"),
        (ApiEndpoint("GET", "https://h/local/module/vnr/report/export_report.php"), "content"),
        (ApiEndpoint("POST", "https://h/api/vnr/course/coursemanagement/handle-action"), "content"),
        (ApiEndpoint("GET", "https://h/pluginfile.php"), "file"),
        (ApiEndpoint("GET", "https://h/theme/moove/js/app.js"), "static"),
        (ApiEndpoint("GET", "https://h/api/local/ai/chatbot/conversation"), "integration"),
        (ApiEndpoint("GET", "https://h/admin/settings.php"), "admin"),
    ]
    for endpoint, expected in cases:
        assert rule_category(endpoint) == expected


def test_rule_category_is_domain_agnostic():
    """The taxonomy must label NON-Moodle apps sensibly (multi-target goal)."""
    cases = [
        (ApiEndpoint("POST", "https://shop/oauth/token"), "auth"),
        (ApiEndpoint("GET", "https://shop/wp-admin/users.php"), "admin"),
        (ApiEndpoint("GET", "https://shop/account/profile"), "user"),
        (ApiEndpoint("GET", "https://shop/api/v2/orders/{id}"), "content"),
        (ApiEndpoint("POST", "https://shop/api/v2/payments"), "content"),
        (ApiEndpoint("POST", "https://shop/graphql"), "integration"),
        (ApiEndpoint("POST", "https://shop/webhooks/stripe"), "integration"),
        (ApiEndpoint("GET", "https://shop/uploads/avatar.png"), "static"),
        (ApiEndpoint("GET", "https://shop/files/download"), "file"),
        (ApiEndpoint("GET", "https://shop/.well-known/security.txt"), "config"),
        (ApiEndpoint("GET", "https://shop/healthz"), "config"),
        (ApiEndpoint("GET", "https://shop/blog/posts/hello-world"), "content"),
    ]
    for endpoint, expected in cases:
        assert rule_category(endpoint) == expected, endpoint.url_template


def test_state_changing_is_side_effect_not_category():
    """A verb like handle-action/delete no longer becomes a category; it drives
    side_effect instead (mutating), even when the method was only inferred."""
    from recon_agent.store.facets import enrich_endpoint

    # js_bundle => method not observed; the verb in the path upgrades it.
    inferred = ApiEndpoint("GET", "https://h/api/course/delete", source="js_bundle")
    enrich_endpoint(inferred)
    assert inferred.side_effect == "mutating"
    assert inferred.method_confidence == "inferred"

    # An OBSERVED GET is trusted as a read and never upgraded by the path.
    observed = ApiEndpoint("GET", "https://h/api/course/delete", source="network",
                           status_codes={200})
    enrich_endpoint(observed)
    assert observed.side_effect == "idempotent"
    assert observed.method_confidence == "observed"


def test_apply_rule_categories_preserves_existing_categories():
    existing = ApiEndpoint("GET", "https://h/course/view.php", category="custom")
    fresh = ApiEndpoint("GET", "https://h/report/export.php")

    assert apply_rule_categories([existing, fresh]) == 1
    assert existing.category == "custom"
    assert fresh.category == "content"   # a real resource path → neutral content
