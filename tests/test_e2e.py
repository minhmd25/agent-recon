"""End-to-end test: full pipeline against the offline fixture SPA.

Runs with LLM disabled (fake/off) so it is deterministic and offline. Asserts:
  - dynamic XHR/fetch endpoints are discovered (not in static HTML)
  - id segments are templated ({id})
  - the logout button is NOT clicked (logout guard)
  - reports are written
"""

import json
from pathlib import Path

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

        result = await ReconOrchestrator(config).run()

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

    # --- id templating: users/42 and users/99 dedup to one {id} --------------
    user_id_eps = [t for t in net_templates if "/api/v1/users/" in t]
    assert any(t.endswith("/users/{id}") for t in user_id_eps), user_id_eps

    # --- inline-JS regex extraction found a non-navigated endpoint -----------
    assert "/api/secret/keys" in joined or "/api/v1/profile" in joined, templates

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

    # --- logout guard: the logout button must NOT have been clicked ----------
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
    skipped = [a for a in actions if not a["performed"] and a["reason"] == "logout"]
    assert skipped, "expected a skipped logout action in the audit log"

    # --- reports written ------------------------------------------------------
    assert result["json_path"]
    assert result["md_path"]
    queue_log_path = Path(result["meta"]["queue_log_path"])
    assert queue_log_path.parent == Path(result["json_path"]).parent
    assert queue_log_path.exists()
    queue_events = [
        json.loads(line)["event"]
        for line in queue_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "init" in queue_events
    assert "visit_start" in queue_events
    assert queue_events[-1] == "done"

    report_payload = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    assert report_payload["meta"]["queue_log_path"] == str(queue_log_path)
    assert "Queue log" in Path(result["md_path"]).read_text(encoding="utf-8")
