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


def test_slug_trap_collapses_after_threshold():
    s = EndpointStore(max_distinct_per_segment=5)
    for i in range(20):
        s.add_api("GET", f"https://x.io/post/title-number-{i}-unique")
    # After enough distinct siblings, the slug position collapses.
    templates = {e.url_template for e in s.api_endpoints}
    assert "https://x.io/post/{slug}" in templates
    # And the total is bounded, not 20.
    assert len(s.api_endpoints) < 20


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


def test_export_is_json_safe():
    import json

    s = EndpointStore()
    s.add_api("GET", "https://x.io/api/me", status=200)
    s.add_route("/x")
    out = s.export()
    json.dumps(out)  # must not raise (sets converted)
    assert out["stats"]["api_count"] == 1
