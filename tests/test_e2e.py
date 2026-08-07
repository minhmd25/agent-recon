"""End-to-end test: full pipeline against the offline fixture SPA.

Runs with LLM disabled (fake/off) so it is deterministic and offline. Asserts:
  - dynamic XHR/fetch endpoints are discovered (not in static HTML)
  - id segments are templated ({id})
  - a configured session-ending control is NOT clicked
  - reports are written
"""

import pytest

from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator
from tests.fixtures.server import FixtureServer


@pytest.mark.asyncio
async def test_full_pipeline_offline(tmp_path):
    with FixtureServer() as server:
        config = ReconConfig(
            target_url=server.base_url,
            output_dir=str(tmp_path),
        )
        config.llm = LLMConfig(enabled=False)
        config.headless = True
        config.budget.max_pages = 30
        config.networkidle_ms = 1500
        config.policy.passive_probe_paths = ["/sitemap.xml", "/openapi.json"]
        config.policy.interaction_always_deny_patterns = [r"Đăng\s+xuất"]

        result = await ReconOrchestrator(config).run()

        # A form submit must not be repeated by the generic button crawler.
        assert server.request_counts["/api/v1/users/invite"] == 1
        # Complex controls must be handled by check/select/set_input_files and
        # still produce exactly one real request.
        assert server.request_counts["/api/v1/users/preferences"] == 1
        # Generic modal handling must dismiss the overlay before continuing,
        # without activating its commercial CTA, background, or scroll loop.
        assert server.request_counts["/api/modal/closed"] == 1
        assert server.request_counts["/api/modal/commercial-action"] == 0
        assert server.request_counts["/api/modal/background-blocked"] == 0
        assert server.request_counts["/api/modal/background-after-close"] == 1
        assert server.request_counts["/api/modal/scrolled-while-open"] == 0
        assert server.request_counts["/api/hidden/should-not-run"] == 0

    export = result["export"]
    endpoints = export["api_endpoints"]
    templates = {e["url_template"] for e in endpoints}
    net_templates = {e["url_template"] for e in endpoints if e["source"] == "network"}
    joined = " ".join(templates)

    # --- dynamic endpoints discovered via REAL network interception ----------
    # (these are only reachable by actually navigating the SPA + clicking, not
    #  from the static HTML — this is the core value prop)
    assert any(t.endswith("/api/v1/dashboard/stats") for t in net_templates), net_templates
    assert any(t.endswith("/api/v1/notifications") for t in net_templates), net_templates
    # hash-route #/post/* navigation fired these
    assert any("posts/hello-world" in t for t in net_templates), net_templates
    # load-more BUTTON click revealed this (not in initial DOM)
    assert any("/api/items" in t for t in net_templates), net_templates
    # aggressive form submit (mutating POST) actually happened
    assert any(e["method"] == "POST" and "users/invite" in e["url_template"]
               for e in endpoints if e["source"] == "network"), net_templates
    assert any(
        e["method"] == "POST" and "users/preferences" in e["url_template"]
        for e in endpoints
        if e["source"] == "network"
    ), net_templates

    # --- id templating: users/42 and users/99 dedup to one {id} --------------
    user_id_eps = [t for t in net_templates if "/api/v1/users/" in t]
    assert any(t.endswith("/users/{id}") for t in user_id_eps), user_id_eps

    # --- inline-JS regex extraction found a non-navigated endpoint -----------
    assert "/api/secret/keys" in joined or "/api/v1/profile" in joined, templates
    assert any(t.endswith("/api/dom-only") for t in templates), templates
    assert any(t.endswith("/api/lazy/declared") for t in templates), templates
    assert any(
        e["method"] == "GET" and e["url_template"].endswith("/api/spec-only/{id}")
        for e in endpoints
    )
    assert any(
        e["method"] == "POST" and e["url_template"].endswith("/api/spec-only/{id}")
        for e in endpoints
    )
    assert any(t.endswith("/sitemap-only") for t in templates), templates
    assert not any(t.endswith("/swagger.json") for t in templates), templates
    assert any(t.endswith("/api/modal/deep") for t in net_templates), net_templates
    assert any(
        e["method"] == "POST" and e["url_template"].endswith("/api/beacon")
        for e in endpoints
    )
    assert any(
        e["resource_type"] == "eventsource" and e["url_template"].endswith("/api/events")
        for e in endpoints
    )
    graphql_endpoints = [
        e
        for e in endpoints
        if e["method"] == "POST" and e["url_template"].endswith("/graphql")
    ]
    assert len(graphql_endpoints) == 1, graphql_endpoints
    assert graphql_endpoints[0]["operation_names"] == [
        "DashboardSummary",
        "RecentActivity",
    ]
    assert graphql_endpoints[0]["param_names"] == ["operationName", "query"]
    for suffix in (
        "/api/frame/loaded",
        "/api/popup/loaded",
        "/api/worker/loaded",
        "/api/scroll/lazy",
        "/api/route/dashboard",
        "/api/route/users",
    ):
        assert any(t.endswith(suffix) for t in net_templates), (suffix, net_templates)

    # --- NO duplicate endpoints (dedup key must be caller-independent) --------
    keys = [f"{e['method']} {e['url_template']} {e['param_names']}" for e in endpoints]
    assert len(keys) == len(set(keys)), f"duplicate endpoints: {keys}"

    # --- NO phantom /v1 substring duplicates ---------------------------------
    phantoms = [t for t in templates if "/v1/dashboard/stats" in t and "/api/" not in t]
    assert not phantoms, f"phantom versioned dups: {phantoms}"

    # --- route/endpoint separation: no API path recorded as a UI route -------
    route_templates = {r["template"] for r in export["routes"]}
    assert not any("/api/" in r for r in route_templates), route_templates
    # hash routes templated on their fragment, not collapsed to '/'
    assert any(r.startswith("#/") for r in route_templates), route_templates
    # no top-level {slug} garbage
    assert not any(r.startswith("#/{slug}") or r.startswith("/{slug}")
                   for r in route_templates), route_templates
    # Ordinary article anchors are scroll targets, not SPA states. The initial
    # cross-document section link is collapsed to /anchor-page and its local
    # #section-one/#section-two links must not enter the crawl queue.
    assert not any("section-one" in r or "section-two" in r for r in route_templates)

    # --- configured session-ending action must NOT have been clicked ---------
    actions = export["actions"]
    logout_clicks = [
        a for a in actions
        if a["performed"] and "logout" in (a["detail"] + a["target"]).lower()
    ]
    assert not logout_clicks, f"logout was triggered: {logout_clicks}"
    # and the fixture's logout flag must be unset (belt and suspenders)
    assert not any("/api/v1/logout" in t for t in net_templates), \
        "logout endpoint was hit — guard failed"
    # it should be recorded as a skipped action
    skipped = [
        a
        for a in actions
        if not a["performed"] and a["reason"] == "policy-always-deny"
    ]
    assert skipped, "expected a policy-skipped action in the audit log"

    # --- reports written ------------------------------------------------------
    assert result["json_path"]
    assert result["md_path"]
