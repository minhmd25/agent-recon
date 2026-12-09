"""Tests for EndpointStore dedup + trap defense."""

from recon_agent.store.endpoint_store import EndpointStore
from recon_agent.store.models import FormSpec


def test_api_dedup_by_template():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/users/1")
    s.add_api("GET", "https://x.io/api/users/2")
    s.add_api("GET", "https://x.io/api/users/3")
    assert len(s.api_endpoints) == 1
    assert s.api_endpoints[0].url_template == "https://x.io/api/users/{id}"
    # raw examples accumulate but are capped at 5
    assert len(s.api_endpoints[0].raw_examples) <= 5


def test_api_method_distinguishes():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/users")
    s.add_api("POST", "https://x.io/api/users")
    assert len(s.api_endpoints) == 2


def test_status_codes_merge():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/me", status=200)
    s.add_api("GET", "https://x.io/api/me", status=401)
    assert s.api_endpoints[0].status_codes == {200, 401}


def test_operation_names_merge_and_export():
    s = EndpointStore()
    s.add_api("POST", "https://x.io/graphql", operation_names=("ListUsers",))
    s.add_api("POST", "https://x.io/graphql", operation_names=("CreateUser",))

    assert s.api_endpoints[0].operation_names == {"ListUsers", "CreateUser"}
    assert s.export()["api_endpoints"][0]["operation_names"] == [
        "CreateUser", "ListUsers"
    ]


def test_weak_bodyless_observation_merges_into_richer_signature():
    for weak_first in (True, False):
        s = EndpointStore()
        observations = [
            {"source": "runtime_call"},
            {
                "param_names": ("operationName", "query"),
                "operation_names": ("ListUsers",),
            },
        ]
        if not weak_first:
            observations.reverse()
        for kwargs in observations:
            s.add_api("POST", "https://x.io/graphql", **kwargs)

        assert len(s.api_endpoints) == 1
        endpoint = s.api_endpoints[0]
        assert endpoint.param_names == ("operationName", "query")
        assert endpoint.operation_names == {"ListUsers"}


def test_source_keeps_strongest_evidence():
    # js_bundle first, then network -> must end up "network" (strongest).
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/me", source="js_bundle")
    s.add_api("GET", "https://x.io/api/me", source="network", status=200)
    assert s.api_endpoints[0].source == "network"
    assert s.api_endpoints[0].sources == {"js_bundle", "network"}

    # network first, then js_bundle -> must STAY "network".
    s2 = EndpointStore()
    s2.add_api("GET", "https://x.io/api/me", source="network", status=200)
    s2.add_api("GET", "https://x.io/api/me", source="js_bundle")
    assert s2.api_endpoints[0].source == "network"


def test_query_param_presence_keeps_distinct():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/search?q=a")
    s.add_api("GET", "https://x.io/search?q=b")  # same key -> dedup
    assert len(s.api_endpoints) == 1


def test_crawl_key_keeps_query_values_and_non_slash_hash_routes():
    s = EndpointStore()

    assert s.canonical_url("https://x.io/admin?tab=users") == s.canonical_url(
        "https://x.io/admin?tab=roles"
    )
    assert s.canonical_url("https://x.io/app#dashboard") == s.canonical_url(
        "https://x.io/app#users"
    )
    assert s.crawl_key("https://x.io/admin?tab=users") != s.crawl_key(
        "https://x.io/admin?tab=roles"
    )
    assert s.crawl_key("https://x.io/app#dashboard") != s.crawl_key(
        "https://x.io/app#users"
    )
    assert s.crawl_key("https://x.io/app#!users").endswith("#!users")


def test_slug_trap_collapses_after_threshold():
    s = EndpointStore(max_distinct_per_segment=5)
    for i in range(20):
        s.add_api("GET", f"https://x.io/post/title-number-{i}-unique")
    # After enough distinct siblings, the slug position collapses.
    templates = {e.url_template for e in s.api_endpoints}
    assert "https://x.io/post/{slug}" in templates
    # And the total is bounded, not 20.
    assert len(s.api_endpoints) < 20


def test_learned_namespace_protects_siblings_without_route_names():
    s = EndpointStore(max_distinct_per_segment=3)
    # A descendant proves the second path position is a namespace context.
    s.add_api("GET", "https://x.io/protocol/alpha/detail")
    for value in ("alpha", "beta", "gamma", "delta"):
        s.add_api("GET", f"https://x.io/protocol/{value}")

    templates = {endpoint.url_template for endpoint in s.api_endpoints}
    assert "https://x.io/protocol/{slug}" not in templates
    assert "https://x.io/protocol/delta" in templates


def test_crawl_query_ignores_only_configured_keys():
    s = EndpointStore(ignored_crawl_query_params=["origin"])

    assert s.crawl_key("https://x.io/page?origin=a&view=one") == s.crawl_key(
        "https://x.io/page?origin=b&view=one"
    )
    assert s.crawl_key("https://x.io/page?origin=a&view=one") != s.crawl_key(
        "https://x.io/page?origin=a&view=two"
    )


def test_routes_separate_from_api():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/users/1")
    s.add_route("/dashboard")
    assert len(s.api_endpoints) == 1
    assert len(s.routes) == 1


def test_route_dedup():
    s = EndpointStore()
    s.add_route("/post/1")
    s.add_route("/post/2")
    assert len(s.routes) == 1
    assert s.routes[0].template == "/post/{id}"


def test_form_dedup():
    s = EndpointStore()
    f1 = FormSpec(action="/login", method="post",
                  fields=[{"name": "user"}, {"name": "pass"}])
    f2 = FormSpec(action="/login", method="post",
                  fields=[{"name": "user"}, {"name": "pass"}])
    s.add_form(f1)
    s.add_form(f2)
    assert len(s.forms) == 1


def test_empty_form_actions_resolve_per_route_before_dedup():
    from recon_agent.browser.dom_extract import parse_forms

    raw = {
        "forms": [
            {
                "action": "",
                "method": "post",
                "selector": "#search",
                "fields": [{"name": "q", "type": "text"}],
            }
        ]
    }
    users_form = parse_forms(raw, action_base="https://x.io/users#tab")[0]
    orders_form = parse_forms(raw, action_base="https://x.io/orders")[0]
    s = EndpointStore()
    s.add_form(users_form)
    s.add_form(orders_form)

    assert users_form.action == "https://x.io/users"
    assert orders_form.action == "https://x.io/orders"
    assert len(s.forms) == 2


def test_shared_footer_form_is_deduped_across_routes():
    s = EndpointStore()
    common = {
        "method": "get",
        "fields": [{"name": "email", "type": "email"}],
        "ui_selector": "main > footer > div > form",
    }
    s.add_form(FormSpec(action="https://x.io/one", **common))
    s.add_form(FormSpec(action="https://x.io/two", **common))

    assert len(s.forms) == 1


def test_export_separates_api_documents_navigation_candidates_and_assets():
    s = EndpointStore(navigation_query_params=["transport"])
    s.add_api("GET", "https://x.io/api/users", resource_type="fetch")
    s.add_api("GET", "https://x.io/page", resource_type="document")
    s.add_api("GET", "https://x.io/page?transport=x", resource_type="fetch")
    s.add_api("GET", "https://x.io/logo.svg", resource_type="fetch")
    s.add_api("GET", "https://x.io/api/inferred", source="js_bundle")

    out = s.export()
    assert out["stats"] | {
        "api_count": 1,
        "candidate_count": 1,
        "document_count": 1,
        "navigation_count": 1,
        "static_asset_count": 1,
        "surface_count": 5,
    } == out["stats"]
    assert {endpoint["kind"] for endpoint in out["api_endpoints"]} == {
        "api", "candidate", "document", "navigation", "static_asset"
    }


def test_navigation_transport_requires_explicit_policy():
    default_store = EndpointStore()
    configured_store = EndpointStore(navigation_query_params=["opaque"])
    url = "https://x.io/page?opaque=state"

    default_store.add_api("GET", url, resource_type="fetch")
    configured_store.add_api("GET", url, resource_type="fetch")

    assert default_store.export()["api_endpoints"][0]["kind"] == "api"
    assert configured_store.export()["api_endpoints"][0]["kind"] == "navigation"


def test_navigation_payload_is_learned_from_response_content_type():
    store = EndpointStore()
    url = "https://x.io/catalog?opaque=state"
    store.add_api("GET", url, resource_type="fetch")

    store.attach_response("GET", url, 200, "text/x-component; charset=utf-8")

    endpoint = store.export()["api_endpoints"][0]
    assert endpoint["kind"] == "navigation"
    assert endpoint["resource_type"] == "navigation"
    assert endpoint["content_types"] == ["text/x-component"]


def test_json_fetch_remains_an_api_without_route_vocabulary():
    store = EndpointStore()
    url = "https://x.io/opaque?state=value"
    store.add_api("GET", url, resource_type="fetch")

    store.attach_response("GET", url, 200, "application/json")

    endpoint = store.export()["api_endpoints"][0]
    assert endpoint["kind"] == "api"
    assert endpoint["content_types"] == ["application/json"]


def test_cancelled_fetch_matching_discovered_ui_state_is_navigation():
    store = EndpointStore()
    store.mark_navigation_url("https://x.io/catalog/item-42")
    store.add_api(
        "GET",
        "https://x.io/catalog/item-42?opaque=state",
        resource_type="fetch",
    )

    assert store.export()["api_endpoints"][0]["kind"] == "navigation"


def test_json_api_wins_over_matching_ui_path_evidence():
    store = EndpointStore()
    url = "https://x.io/catalog/item-42"
    store.mark_navigation_url(url)
    store.add_api("GET", url, resource_type="fetch")
    store.attach_response("GET", url, 200, "application/json")

    assert store.export()["api_endpoints"][0]["kind"] == "api"


def test_strong_document_observation_replaces_weak_bundle_resource_type():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/contact", source="js_bundle")
    s.add_api(
        "GET",
        "https://x.io/contact",
        resource_type="document",
        source="network",
        status=200,
    )

    endpoint = s.export()["api_endpoints"][0]
    assert endpoint["resource_type"] == "document"
    assert endpoint["kind"] == "document"


def test_success_and_blocked_counts_use_actionable_apis_only():
    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/ok", status=200)
    s.add_api("GET", "https://x.io/api/private", status=401)
    s.add_api("GET", "https://x.io/page", resource_type="document", status=200)
    s.add_api("GET", "https://x.io/blocked", resource_type="document", status=403)

    stats = s.export()["stats"]
    assert stats["successful_count"] == 1
    assert stats["blocked_count"] == 1
    assert stats["successful_surface_count"] == 2
    assert stats["blocked_surface_count"] == 2


def test_export_is_json_safe():
    import json

    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/me", status=200)
    s.add_route("/x")
    out = s.export()
    json.dumps(out)  # must not raise (sets converted)
    assert out["stats"]["api_count"] == 1
