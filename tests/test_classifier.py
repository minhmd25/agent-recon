"""Tests for evidence-bounded endpoint enrichment (offline)."""

import pytest

from recon_agent.agent.classifier import classify_endpoints, enrich_endpoints
from recon_agent.store.models import ApiEndpoint


class _StubClient:
    """Minimal client that echoes schema-valid enrichment per index."""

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
        return {
            "endpoints": [
                {
                    "i": i,
                    "category": "data",
                    "summary": f"Likely data endpoint {i}",
                    "sensitivity": "unknown",
                    "auth_likelihood": "unknown",
                    "confidence": 0.5,
                    "evidence_basis": "URL template and HTTP method only",
                }
                for i in indices
            ]
        }


@pytest.mark.asyncio
async def test_index_mapping_back_to_long_keys():
    eps = [
        ApiEndpoint("GET", "http://h/api/v1/dashboard/stats"),
        ApiEndpoint("POST", "http://h/api/v1/users/invite"),
        ApiEndpoint("GET", "http://h/api/v1/search"),
    ]
    mapping = await classify_endpoints(eps, _StubClient())
    # Every endpoint's full key got a category (no truncation/echo mismatch).
    assert mapping[eps[0].key()] == "data"
    assert mapping[eps[1].key()] == "data"
    assert mapping[eps[2].key()] == "data"
    assert len(mapping) == 3


@pytest.mark.asyncio
async def test_enrichment_contains_auditable_fields_and_compact_evidence():
    ep = ApiEndpoint(
        "POST",
        "http://h/api/v1/users/invite",
        param_names=("email",),
        status_codes={201, 401},
        sources={"network"},
        resource_type="fetch",
    )
    mapping = await enrich_endpoints([ep], _StubClient())
    annotation = mapping[ep.key()]
    assert annotation == {
        "category": "data",
        "summary": "Likely data endpoint 0",
        "sensitivity": "unknown",
        "auth_likelihood": "unknown",
        "confidence": 0.5,
        "evidence_basis": "URL template and HTTP method only",
    }


@pytest.mark.asyncio
async def test_missing_entry_gets_one_targeted_repair_call():
    class _Repairing(_StubClient):
        def __init__(self):
            self.calls = 0

        async def complete_json(self, system, user, schema, label=""):
            self.calls += 1
            payload = await super().complete_json(system, user, schema, label)
            if self.calls == 1:
                payload["endpoints"] = payload["endpoints"][:1]
            return payload

    client = _Repairing()
    eps = [ApiEndpoint("GET", f"http://h/api/{i}") for i in range(2)]
    mapping = await enrich_endpoints(eps, client)
    assert set(mapping) == {ep.key() for ep in eps}
    assert client.calls == 2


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
