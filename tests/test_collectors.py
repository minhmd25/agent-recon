"""Network collector regressions for request signatures and script ordering."""

import json
from types import SimpleNamespace

import pytest

from recon_agent.browser.collectors import (
    NetworkCollector,
    _param_names,
    _semantic_resource_type,
    drain_routes,
)
from recon_agent.config import ScopeConfig
from recon_agent.safety.scope import ScopeGuard
from recon_agent.store.endpoint_store import EndpointStore


class _Request:
    def __init__(self, url, *, resource_type="fetch", method="POST", body=None, headers=None):
        self.url = url
        self.resource_type = resource_type
        self.method = method
        self.post_data = body
        self.headers = headers or {}


def test_json_body_does_not_become_a_parameter_name():
    body = json.dumps(
        {
            "operationName": "DashboardSummary",
            "query": "query DashboardSummary { dashboard { total } }",
        }
    )

    assert _param_names(
        "https://example.test/graphql?tenant=one",
        body,
        "application/json; charset=utf-8",
    ) == ("operationName", "query", "tenant")


def test_router_state_header_marks_cancelled_fetch_as_navigation():
    assert _semantic_resource_type(
        "fetch",
        {"x-framework-router-state": "opaque-state"},
    ) == "navigation"
    assert _semantic_resource_type(
        "fetch",
        {"accept": "application/json"},
    ) == "fetch"


def test_graphql_operations_merge_through_real_collector_path():
    store = EndpointStore()
    scope = ScopeGuard(ScopeConfig(hosts=["example.test"]))
    collector = NetworkCollector(store, scope)

    for operation in ("ListUsers", "CreateUser"):
        collector._on_request(
            _Request(
                "https://example.test/graphql",
                body=json.dumps(
                    {
                        "operationName": operation,
                        "query": f"query {operation} {{ users {{ id }} }}",
                    }
                ),
                headers={"content-type": "application/json"},
            )
        )

    assert len(store.api_endpoints) == 1
    endpoint = store.api_endpoints[0]
    assert endpoint.param_names == ("operationName", "query")
    assert endpoint.operation_names == {"ListUsers", "CreateUser"}
    assert not any("ListUsers" in name or "CreateUser" in name for name in endpoint.param_names)


def test_script_urls_preserve_first_seen_order():
    collector = NetworkCollector(
        EndpointStore(), ScopeGuard(ScopeConfig(hosts=["example.test"]))
    )
    first = _Request(
        "https://example.test/a.js", resource_type="script", method="GET"
    )
    second = _Request(
        "https://example.test/lazy.js", resource_type="script", method="GET"
    )

    collector._on_request(first)
    collector._on_request(second)
    collector._on_request(first)

    assert collector.script_urls == [first.url, second.url]


def test_response_evidence_stays_with_its_request_signature():
    store = EndpointStore()
    collector = NetworkCollector(store, ScopeGuard(ScopeConfig(hosts=["example.test"])))
    url = "https://example.test/api/items"
    for body, status in ((None, 400), ({"name": "value"}, 200), ({"id": 1}, 422)):
        request = _Request(url, body=json.dumps(body) if body is not None else None)
        collector._on_request(request)
        collector._on_response(SimpleNamespace(url=url, request=request, status=status))

    assert {endpoint.param_names: endpoint.status_codes for endpoint in store.api_endpoints} == {
        (): {400},
        ("name",): {200},
        ("id",): {422},
    }


@pytest.mark.asyncio
async def test_replace_state_document_anchor_is_not_recorded_as_spa_route():
    class _Page:
        url = "https://example.test/docs#authentication"

        async def evaluate(self, expression, value=None):
            if value is None:
                return [
                    {
                        "path": "/docs#authentication",
                        "type": "replaceState",
                    }
                ]
            return value == "authentication"

    store = EndpointStore()
    discovered = await drain_routes(_Page(), store)

    assert discovered == []
    assert store.routes == []


def test_collector_tracks_challenges_and_endpoint_sequence():
    store = EndpointStore()
    collector = NetworkCollector(
        store,
        ScopeGuard(ScopeConfig(hosts=["example.test"])),
        challenge_url_patterns=[r"/opaque-gate/"],
        challenge_status_codes={799},
    )
    marker = collector.mark()
    collector._on_request(_Request("https://example.test/api/one", method="GET"))
    assert collector.keys_since(marker) == [store.api_endpoints[0].key()]

    response = SimpleNamespace(
        url="https://example.test/opaque-gate/token",
        status=503,
        request=_Request(
            "https://example.test/opaque-gate/token",
            resource_type="document",
            method="GET",
        ),
    )
    collector._on_response(response)
    assert collector.challenge_detected is True
    assert collector.consecutive_blocked_documents == 1


def test_nonstandard_challenge_status_requires_policy():
    response = SimpleNamespace(
        url="https://example.test/opaque",
        status=799,
        request=_Request(
            "https://example.test/opaque", resource_type="document", method="GET"
        ),
    )
    plain = NetworkCollector(
        EndpointStore(), ScopeGuard(ScopeConfig(hosts=["example.test"]))
    )
    configured = NetworkCollector(
        EndpointStore(),
        ScopeGuard(ScopeConfig(hosts=["example.test"])),
        challenge_status_codes={799},
    )

    plain._on_response(response)
    configured._on_response(response)

    assert plain.challenge_detected is False
    assert configured.challenge_detected is True
