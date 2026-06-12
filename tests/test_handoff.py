"""Tests for the OWASP-checklist handoff layer (plan KE_HOACH §B).

Covers the deterministic facet enrichment, the catalog builder + ReconCatalog
accessor, the workplan adapter (incl. the restricted predicate evaluator), and an
end-to-end check that a --no-llm crawl still produces categorized, faceted
artifacts that load and query.
"""

import os

import pytest

from recon_agent.agent.classifier import apply_rule_categories
from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.handoff.catalog import ReconCatalog, build_catalog
from recon_agent.handoff.planner import _eval_predicate, build_workplan, load_rules
from recon_agent.orchestrator import ReconOrchestrator
from recon_agent.store.endpoint_store import EndpointStore
from recon_agent.store.facets import enrich_endpoint, enrich_store
from recon_agent.store.models import ApiEndpoint
from tests.fixtures.server import FixtureServer

# --- facets --------------------------------------------------------------------


def test_enrich_endpoint_derives_facets():
    ep = ApiEndpoint(
        method="post",
        url_template="http://h/api/users/{id}",
        param_names=("name",),
        status_codes={403, 200},
    )
    enrich_endpoint(ep)
    assert ep.auth_required is True            # 403 seen
    assert ep.side_effect == "mutating"        # POST
    assert ep.has_path_params is True
    assert ep.path_param_types == ("id",)
    assert ep.accepts_body is True
    # equiv_class: "<auth>:<METHOD> <path>" — host dropped, query stripped, and
    # auth-gated (403 seen) so the prefix is "a".
    assert ep.equiv_class == "a:POST /api/users/{id}"

    get_ep = ApiEndpoint(method="get", url_template="http://h/api/list", status_codes={200})
    enrich_endpoint(get_ep)
    assert get_ep.side_effect == "idempotent"
    assert get_ep.auth_required is False
    assert get_ep.has_path_params is False
    assert get_ep.accepts_body is False


def test_route_fragment_flags_js_scraped_relative_routes():
    """A js_bundle path with no extension / known prefix / observed status is a
    client-router fragment (apiBase + '/delete'), not a confirmed endpoint."""
    store = EndpointStore()
    store.add_api("GET", "http://h/delete", source="js_bundle")              # bare fragment
    store.add_api("GET", "http://h/history/delete-all", source="js_bundle")  # bare fragment
    store.add_api("GET", "http://h/admin/roles.php", source="js_bundle")     # real server path (.php)
    store.add_api("GET", "http://h/api/local/ai", source="js_bundle")        # known backend prefix
    store.add_api("GET", "http://h/checkout", source="network", status=200)  # observed -> not a fragment
    enrich_store(store)
    by = {e.url_template: e for e in store.api_endpoints}
    assert by["http://h/delete"].route_fragment is True
    assert by["http://h/history/delete-all"].route_fragment is True
    assert by["http://h/admin/roles.php"].route_fragment is False
    assert by["http://h/api/local/ai"].route_fragment is False
    assert by["http://h/checkout"].route_fragment is False


def test_workplan_cap_keeps_real_endpoints_over_fragments():
    """Route fragments rank last under the cap, so confirmed endpoints survive."""
    store = EndpointStore()
    # one real, observed, param-bearing endpoint + many phantom fragments
    store.add_api("GET", "http://h/admin/report.php?id=1", source="network", status=200)
    for i in range(60):
        store.add_api("GET", f"http://h/frag{i}/delete", source="js_bundle")
    enrich_store(store)
    cat = ReconCatalog(build_catalog(store.export(), {}))
    rules = {"W": {"scope": "endpoint", "where": "param_names or route_fragment"}}
    targets = build_workplan(cat, rules, cap=5)["W"]["targets"]
    # the real endpoint must be within the (capped) survivors, not crowded out.
    assert any("/admin/report.php" in t["key"] for t in targets)


def test_auth_required_inferred_on_authenticated_run():
    """On an authenticated crawl the app answers 200 (not 401/403), so
    auth_required must be inferred for the logged-in surface — except clearly
    public paths (login flow, static assets, metadata probes)."""
    store = EndpointStore()
    store.add_api("GET", "http://h/admin/users/42", source="network", status=200)
    store.add_api("GET", "http://h/login", source="network", status=200)
    store.add_api("GET", "http://h/robots.txt", source="document", status=200)
    static = store.add_api("GET", "http://h/static/app.js", source="network", status=200)
    static.category = "static"

    enrich_store(store, authenticated=True)
    by = {e.url_template: e for e in store.api_endpoints}
    assert by["http://h/admin/users/{id}"].auth_required is True   # protected
    assert by["http://h/login"].auth_required is False             # auth flow
    assert by["http://h/robots.txt"].auth_required is False        # probe path
    assert by["http://h/static/app.js"].auth_required is False     # static

    # Unauthenticated run: only an actual 401/403 marks auth_required.
    store2 = EndpointStore()
    store2.add_api("GET", "http://h/admin/x", source="network", status=200)
    store2.add_api("GET", "http://h/secret", source="network", status=403)
    enrich_store(store2, authenticated=False)
    by2 = {e.url_template: e for e in store2.api_endpoints}
    assert by2["http://h/admin/x"].auth_required is False
    assert by2["http://h/secret"].auth_required is True


def test_enrich_endpoint_body_and_confidence_facets():
    """body_content_type/accepts_file come from the request CT; confidence from source."""
    store = EndpointStore()
    store.add_api("POST", "http://h/api/upload", source="network",
                  content_type="multipart/form-data; boundary=x")
    store.add_api("POST", "http://h/api/save", source="network",
                  content_type="application/json")
    store.add_api("GET", "http://h/guessed", source="js_bundle")
    enrich_store(store)
    by_tmpl = {e.url_template: e for e in store.api_endpoints}

    upload = by_tmpl["http://h/api/upload"]
    assert upload.body_content_type == "multipart"
    assert upload.accepts_file is True
    assert upload.confidence == 1.0           # network = strongest

    save = by_tmpl["http://h/api/save"]
    assert save.body_content_type == "json"
    assert save.accepts_file is False

    guessed = by_tmpl["http://h/guessed"]
    assert guessed.confidence < 1.0           # js_bundle = weaker evidence


def test_enrich_form_assigns_neutral_category_from_action():
    """A form gets the same neutral category as its action URL, so form-scoped
    WSTG rules (password policy on auth forms, upload on file forms) can filter."""
    from recon_agent.store.facets import enrich_form
    from recon_agent.store.models import FormSpec

    login = enrich_form(FormSpec(action="https://h/login/index.php", method="post",
                                 fields=[{"name": "password", "type": "password"}]))
    upload = enrich_form(FormSpec(action="https://h/admin/uploaduser.php", method="post",
                                  fields=[{"name": "userfile", "type": "hidden"}]))
    assert login.category == "auth"
    assert upload.category == "admin"      # /admin wins over content
    assert upload.accepts_file is True


def test_enrich_form_resolves_side_effect_and_auth():
    """Every exported form must carry a real side_effect (never the DOM extractor's
    "unknown" default) and an auth_required flag, so mutating-form and authz WSTG
    rules get honest candidates even for forms the crawl never submitted."""
    from recon_agent.store.facets import enrich_form
    from recon_agent.store.models import SIDE_EFFECT_UNKNOWN, FormSpec

    # A POST form on the authenticated surface -> mutating + auth-gated.
    edit = enrich_form(
        FormSpec(action="https://h/admin/editrole.php", method="post",
                 fields=[{"name": "name", "type": "text"}]),
        authenticated=True,
    )
    assert edit.side_effect == "mutating"
    assert edit.auth_required is True

    # A GET search form with no sensitive field -> idempotent.
    search = enrich_form(
        FormSpec(action="https://h/search.php", method="get",
                 fields=[{"name": "q", "type": "search"}]),
        authenticated=True,
    )
    assert search.side_effect == "idempotent"

    # The login form is public surface even on an authenticated run.
    login = enrich_form(
        FormSpec(action="https://h/login/index.php", method="post",
                 fields=[{"name": "password", "type": "password"}]),
        authenticated=True,
    )
    assert login.auth_required is False

    # An unauthenticated run never flags a form auth_required.
    anon = enrich_form(
        FormSpec(action="https://h/admin/editrole.php", method="post",
                 fields=[{"name": "name", "type": "text"}]),
        authenticated=False,
    )
    assert anon.auth_required is False
    assert anon.side_effect == "mutating"  # still resolved, never "unknown"
    assert anon.side_effect != SIDE_EFFECT_UNKNOWN


def test_apply_rule_categories_and_enrich_run_offline():
    """The deterministic category + facet pass works without any LLM (the fix for
    the 'category=null' gap on --no-llm runs)."""
    store = EndpointStore()
    store.add_api("POST", "http://h/api/auth/login", source="network")
    store.add_api("GET", "http://h/api/admin/roles", source="network")
    store.add_api("GET", "http://h/api/items/42", source="network")

    n = apply_rule_categories(store.api_endpoints)
    enrich_store(store)

    cats = {e.url_template: e.category for e in store.api_endpoints}
    assert n >= 2  # auth + admin recognised by rules
    assert cats["http://h/api/auth/login"] == "auth"
    assert any(e.has_path_params for e in store.api_endpoints)  # /items/{id}


# --- catalog + accessor --------------------------------------------------------


def test_build_catalog_groups_equiv_and_counts():
    catalog = build_catalog(_sample_catalog_export(), {})
    cat = ReconCatalog(catalog)
    # /search?q= and /search?q=&sort= collapse into one equiv class
    classes = catalog["equiv_classes"]
    search_classes = [k for k in classes if "/api/search" in k]
    assert search_classes and len(classes[search_classes[0]]) == 2
    assert cat.counts()["endpoints"] == 3
    # facet search
    mutating = cat.search(mutating=True)
    assert mutating and all(e["side_effect"] == "mutating" for e in mutating)


def _sample_catalog_export() -> dict:
    store = EndpointStore()
    store.add_api("GET", "http://h/api/search?q=1", source="network")
    store.add_api("GET", "http://h/api/search?q=1&sort=2", source="network")
    store.add_api("DELETE", "http://h/api/users/7", source="network")
    apply_rule_categories(store.api_endpoints)
    enrich_store(store)
    return store.export()


def test_reconcatalog_search_filters():
    cat = ReconCatalog(build_catalog(_sample_catalog_export(), {}))
    assert cat.search(has_path_params=True)  # /users/{id}
    assert cat.search(method="GET")
    assert cat.search(category="nonexistent") == []


def test_route_trigger_edges_emitted_in_catalog():
    """route → triggers → endpoint edges flow from recorded triggers (KE_HOACH §B.3)."""
    store = EndpointStore()
    ep = store.add_api("GET", "http://h/api/items", source="network")
    store.add_route("/dashboard", discovered_via="link")
    store.record_triggers_for_path("/dashboard", {ep.key()})
    enrich_store(store)

    cat = ReconCatalog(build_catalog(store.export(), {}))
    trigger_edges = cat.edges(rel="triggers")
    assert trigger_edges, "expected a route→endpoint trigger edge"
    assert trigger_edges[0]["dst_key"] == ep.key().rstrip()
    # the resolved accessor returns the triggered endpoint
    triggered = cat.triggered_by(trigger_edges[0]["src_key"])
    assert triggered and triggered[0]["url_template"] == "http://h/api/items"


# --- predicate evaluator -------------------------------------------------------


def test_predicate_evaluator_handles_facets_and_blocks_code():
    env = {"has_path_params": True, "auth_required": True, "category": "admin",
           "side_effect": "mutating", "param_names": ["q"]}
    assert _eval_predicate("has_path_params and auth_required", env) is True
    assert _eval_predicate("category == 'admin'", env) is True
    assert _eval_predicate("category == 'user'", env) is False
    assert _eval_predicate("category in ['admin', 'user']", env) is True
    assert _eval_predicate("param_names", env) is True       # truthy list
    assert _eval_predicate("", env) is True                  # empty => match all
    # anything beyond names/bools/compares/literals is rejected (returns False).
    assert _eval_predicate("__import__('os').system('x')", env) is False
    assert _eval_predicate("ep.__class__", env) is False


# --- workplan ------------------------------------------------------------------


def test_build_workplan_selects_caps_and_host_scope():
    cat = ReconCatalog(build_catalog(_sample_catalog_export(), {"cookies": [{"name": "s"}]}))
    rules = {
        "WSTG-HOST": {"scope": "host", "note": "tls"},
        "WSTG-SQLI": {"scope": "endpoint", "where": "param_names", "cap_per": "equiv_class"},
        "WSTG-CSRF": {"scope": "endpoint", "where": "mutating and cookie_auth"},
        "WSTG-NONE": {"scope": "endpoint", "where": "category == 'doesnotexist'"},
    }
    plan = build_workplan(cat, rules)

    assert plan["WSTG-HOST"]["targets"] == [{"key": "HOST", "reason": "target-level check"}]
    # the two /search variants share an equiv class -> capped to one representative
    sqli_keys = [t["key"] for t in plan["WSTG-SQLI"]["targets"]]
    assert sum("/api/search" in k for k in sqli_keys) == 1
    # CSRF: DELETE endpoint + cookie auth present
    assert any("DELETE" in t["key"] for t in plan["WSTG-CSRF"]["targets"])
    assert plan["WSTG-NONE"]["targets"] == []


def test_default_wstg_map_is_loadable_and_builds():
    rules = load_rules()
    assert "WSTG-INPV-05" in rules
    cat = ReconCatalog(build_catalog(_sample_catalog_export(), {}))
    plan = build_workplan(cat, rules)
    assert "WSTG-INPV-05" in plan
    # every rule produced an entry
    assert set(plan.keys()) == set(rules.keys())


# --- end to end ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_handoff_artifacts_written_with_llm_off(tmp_path):
    with FixtureServer() as server:
        config = ReconConfig(target_url=server.base_url, output_dir=str(tmp_path))
        config.llm = LLMConfig(enabled=False)
        config.headless = True
        config.budget.max_pages = 20
        config.networkidle_ms = 1000
        orch = ReconOrchestrator(config)
        result = await orch.run()
        run_dir = orch.config.output_dir

    eps = result["export"]["api_endpoints"]
    assert eps, "fixture crawl should discover endpoints"
    # facets present on every endpoint even with the LLM disabled.
    for e in eps:
        assert "auth_required" in e and "side_effect" in e and "equiv_class" in e

    # all three handoff artifacts exist.
    for name in ("target_profile.json", "catalog.json", "workplan.json"):
        assert os.path.exists(os.path.join(run_dir, name)), f"missing {name}"

    # the accessor loads and answers a purpose query + a workplan slice.
    cat = ReconCatalog.load(run_dir)
    assert cat.counts()["endpoints"] == len(eps)
    assert isinstance(cat.workplan("WSTG-INPV-05"), list)
    assert "WSTG-CONF-07" in cat.toc()["wstg_items"]
