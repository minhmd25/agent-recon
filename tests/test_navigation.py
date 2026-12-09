"""Focused crawl-target resolution and convergence tests."""

from types import SimpleNamespace

import pytest

from recon_agent.browser.spa_nav import SpaNavigator
from recon_agent.browser.url_families import (
    StateFingerprint,
    UrlFamilyTracker,
    target_identity,
)
from recon_agent.config import ReconConfig
from recon_agent.safety.rate_limit import RateLimiter
from recon_agent.safety.scope import ScopeGuard
from recon_agent.store.endpoint_store import EndpointStore

_EMPTY_DOM = {
    "links": [],
    "forms": [],
    "buttons": [],
    "inputs": [],
    "api_endpoints": [],
    "active_modal": None,
}
_SAME_STATE = StateFingerprint(frozenset({"form:get:q", "count:buttons:2-4"}))


class _Engine:
    def __init__(self, scope):
        self.scope = scope
        self.page = None


def _navigator(respect_robots: bool = False) -> SpaNavigator:
    config = ReconConfig(target_url="https://example.test/app/").finalize()
    config.scope.respect_robots = respect_robots
    scope = ScopeGuard(config.scope)
    return SpaNavigator(
        _Engine(scope), EndpointStore(), config, RateLimiter(None)
    )


def test_relative_links_resolve_against_current_page():
    nav = _navigator()

    assert nav._to_navigable("child", "https://example.test/app/") == (
        "https://example.test/app/child"
    )
    assert nav._to_navigable("../other", "https://example.test/app/deep/") == (
        "https://example.test/app/other"
    )
    assert nav._to_navigable("?page=2", "https://example.test/app/") == (
        "https://example.test/app/?page=2"
    )
    assert nav._to_navigable("#/users", "https://example.test/other/") == (
        "https://example.test/app/#/users"
    )


def test_target_identity_is_exact_and_not_learned():
    assert target_identity("HTTPS://Example.Test/items/1/?b=2&a=1") == (
        "https://example.test/items/1?a=1&b=2"
    )
    assert target_identity("https://example.test/items/1") != target_identity(
        "https://example.test/items/2"
    )


def test_navigation_filters_scope_robots_assets_and_traps():
    nav = _navigator(respect_robots=True)
    nav.engine.scope.set_robots("User-agent: *\nDisallow: /private\n")

    assert nav._to_navigable("https://outside.test/x", "https://example.test/") is None
    assert nav._to_navigable("/private/x", "https://example.test/") is None
    assert nav._to_navigable("/static/app.js", "https://example.test/") is None
    assert nav._to_navigable("/public-key.asc", "https://example.test/") is None
    assert nav._to_navigable("/a/b/a/b/a/b", "https://example.test/") is None


def test_url_family_learning_has_no_route_vocabulary_exceptions():
    tracker = UrlFamilyTracker(3)
    urls = [
        "https://example.test/catalog/item-one/details",
        "https://example.test/catalog/settings/details",
        "https://example.test/catalog/recommend/details",
    ]
    tracker.observe(urls)

    assert len({tracker.shape(url) for url in urls}) == 1


def test_state_fingerprints_can_reopen_a_structural_family():
    tracker = UrlFamilyTracker(3)
    urls = [
        "https://example.test/catalog/a/details",
        "https://example.test/catalog/b/details",
        "https://example.test/catalog/c/details",
    ]
    tracker.observe(urls)
    common = StateFingerprint(frozenset({"form:get:q", "count:buttons:2-4"}))
    distinct = StateFingerprint(frozenset({"form:post:file", "count:buttons:10-24"}))
    tracker.record_state(urls[0], common)
    tracker.record_state(urls[1], common)

    assert tracker.is_equivalent_family(
        urls[2], min_samples=2, similarity_threshold=0.85
    )

    tracker.record_state(urls[2], distinct)
    assert not tracker.is_equivalent_family(
        urls[2], min_samples=2, similarity_threshold=0.85
    )

    # A single incidental outlier must not permanently poison a stable family.
    tracker.record_state(urls[0], common)
    tracker.record_state(urls[1], common)
    assert tracker.is_equivalent_family(
        urls[2], min_samples=2, similarity_threshold=0.85
    )
    assert tracker.equivalence_stats(
        urls[2], min_samples=2, similarity_threshold=0.85
    ) == (5, 4, 4)


def test_state_fingerprint_ignores_opaque_css_ids_and_endpoint_values():
    first = {
        **_EMPTY_DOM,
        "buttons": [
            {
                "selector": "#radix-_R_ab12_-trigger-Model\\ One > button:nth-of-type(1)",
                "type": "button",
            }
        ],
        "api_endpoints": ["/api/models/alpha?locale=en"],
    }
    second = {
        **_EMPTY_DOM,
        "buttons": [
            {
                "selector": "#custom-content-xyz-trigger-Other\\ Name > button:nth-of-type(9)",
                "type": "button",
            }
        ],
        "api_endpoints": ["/api/models/beta?locale=vi"],
    }

    assert StateFingerprint.from_interactions(first) == (
        StateFingerprint.from_interactions(second)
    )


def test_periodic_family_probe_does_not_leave_gate_open():
    nav = _navigator()
    nav.config.budget.max_pages_per_url_template = 2
    nav.config.budget.min_state_samples_per_family = 2
    nav.config.budget.family_probe_interval = 3
    nav._family_tracker = UrlFamilyTracker(3)
    urls = [
        f"https://example.test/models/model-{index}/providers"
        for index in range(10)
    ]
    nav._family_tracker.observe(urls)
    for url in urls[:2]:
        nav._family_tracker.record_state(url, _SAME_STATE)
    nav._visited_targets.extend(urls[:2])

    decisions = [nav._should_skip_equivalent_target(url) for url in urls[2:8]]

    assert decisions == [True, True, False, True, True, False]


@pytest.mark.asyncio
async def test_crawl_visits_distinct_query_and_hash_states():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl(
        "https://example.test/admin?tab=users",
        seeds=[
            "https://example.test/admin?tab=roles",
            "https://example.test/app#dashboard",
            "https://example.test/app#users",
            "https://example.test/app#!users",
        ],
    )

    assert visited == [
        "https://example.test/admin?tab=users",
        "https://example.test/admin?tab=roles",
        "https://example.test/app#dashboard",
        "https://example.test/app#users",
        "https://example.test/app#!users",
    ]


@pytest.mark.asyncio
async def test_live_routes_are_explored_before_sitemap_seed_backlog():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        if base_state.endswith("/root"):
            return ["/live-route"]
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl(
        "https://example.test/root",
        seeds=[
            "https://example.test/sitemap-one",
            "https://example.test/sitemap-two",
        ],
    )

    assert visited[:3] == [
        "https://example.test/root",
        "https://example.test/live-route",
        "https://example.test/sitemap-one",
    ]


@pytest.mark.asyncio
async def test_novelty_queue_rotates_away_from_sampled_family():
    nav = _navigator()
    nav._family_tracker = UrlFamilyTracker(3)
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        if base_state.endswith("/root"):
            return [
                "/models/model-a/providers",
                "/models/model-b/providers",
                "/models/model-c/providers",
                "/distinct",
            ]
        nav._family_tracker.record_state(base_state, _SAME_STATE)
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl("https://example.test/root")

    assert visited[:3] == [
        "https://example.test/root",
        "https://example.test/models/model-a/providers",
        "https://example.test/distinct",
    ]


@pytest.mark.asyncio
async def test_dynamic_route_family_quota_caps_intermediate_slugs():
    nav = _navigator()
    nav.config.budget.max_pages_per_url_template = 2
    nav.config.budget.min_state_samples_per_family = 2
    nav._family_tracker = UrlFamilyTracker(3)
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        if base_state.endswith("/root"):
            return [f"/models/model-{index}/providers" for index in range(20)]
        nav._family_tracker.record_state(base_state, _SAME_STATE)
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl("https://example.test/root")

    model_pages = [url for url in visited if "/models/" in url]
    assert len(model_pages) == 2
    assert nav.family_targets_skipped == 18


@pytest.mark.asyncio
async def test_dequeue_observation_backstops_queue_producers():
    nav = _navigator()
    nav.config.budget.max_pages_per_url_template = 2
    nav.config.budget.min_state_samples_per_family = 2
    nav.config.budget.family_probe_interval = 0
    nav._family_tracker = UrlFamilyTracker(3)
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        if base_state.endswith("/root"):
            return [f"/models/model-{index}/providers" for index in range(20)]
        nav._family_tracker.record_state(base_state, _SAME_STATE)
        return []

    # Simulate a future queue producer that admits targets but does not perform
    # eager family learning. The dequeue invariant must still converge.
    nav._admit_family_targets = lambda targets: targets
    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl("https://example.test/root")

    assert len([url for url in visited if "/models/" in url]) == 2
    assert nav.family_targets_skipped == 18


@pytest.mark.asyncio
async def test_dynamic_family_quota_retroactively_caps_incremental_discovery():
    nav = _navigator()
    nav.config.budget.max_pages_per_url_template = 2
    nav.config.budget.min_state_samples_per_family = 2
    nav._family_tracker = UrlFamilyTracker(3)
    nav.engine.page = SimpleNamespace(url="about:blank")
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    async def explore(base_state, depth):
        if base_state.endswith("/root"):
            return ["/models/model-0/providers"]
        if "/models/model-" in base_state:
            nav._family_tracker.record_state(base_state, _SAME_STATE)
            index = int(base_state.split("model-")[1].split("/")[0])
            return [f"/models/model-{index + 1}/providers"]
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl("https://example.test/root")

    assert len([url for url in visited if "/models/" in url]) == 2
    assert nav.family_targets_skipped == 1


@pytest.mark.asyncio
async def test_crawl_time_budget_stops_before_draining_queue(monkeypatch):
    nav = _navigator()
    nav.config.budget.max_crawl_seconds = 1
    nav.engine.page = SimpleNamespace(url="about:blank")
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(
        "recon_agent.browser.spa_nav.time.monotonic",
        lambda: next(ticks, 2.0),
    )

    await nav.crawl(
        "https://example.test/root",
        seeds=["https://example.test/never-visited"],
    )

    assert nav.pages_visited == 0
    assert nav.stop_reason == "crawl time budget exhausted (1s)"


@pytest.mark.asyncio
async def test_low_yield_click_streak_stops_page_exploration(monkeypatch):
    nav = _navigator()
    nav.config.budget.max_interactions_per_page = 10
    nav.config.budget.max_consecutive_no_discovery_interactions = 3
    nav.config.budget.max_interaction_seconds_per_page = 0
    base = "https://example.test/root"
    nav.engine.page = SimpleNamespace(url=base)
    buttons = [
        {
            "selector": f"#button-{index}",
            "text": f"Button {index}",
            "visible": True,
            "enabled": True,
            "is_navigation_control": True,
        }
        for index in range(10)
    ]
    raw = {**_EMPTY_DOM, "buttons": buttons}
    clicks = []

    async def extract(_page):
        return raw

    async def no_op(*_args, **_kwargs):
        return None

    async def no_routes(*_args, **_kwargs):
        return []

    async def click(selector, _label):
        clicks.append(selector)
        return "ok"

    monkeypatch.setattr("recon_agent.browser.spa_nav.extract_interactions", extract)
    monkeypatch.setattr("recon_agent.browser.spa_nav.drain_init_calls", no_op)
    monkeypatch.setattr("recon_agent.browser.spa_nav.drain_routes", no_routes)
    nav._reveal_lazy_content = no_op
    nav._record_route_triggers = no_op
    nav._safe_click = click

    await nav._explore_current(base, 0)

    assert len(clicks) == 3
    assert nav.low_yield_page_stops == 1


@pytest.mark.asyncio
async def test_challenge_detection_stops_seed_queue_immediately():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="about:blank")
    nav.engine.collector = SimpleNamespace(
        challenge_detected=True,
        challenge_url="https://example.test/.well-known/vercel/security/request-challenge",
        consecutive_blocked_documents=0,
    )
    visited = []

    async def visit(url):
        visited.append(url)
        nav.engine.page.url = url

    nav._visit_base = visit
    await nav.crawl(
        "https://example.test/root",
        seeds=["https://example.test/never-visited"],
    )

    assert visited == ["https://example.test/root"]
    assert nav.stop_reason.startswith("anti-automation challenge detected")


def test_content_anchors_are_skipped_but_plain_hash_routes_are_kept():
    nav = _navigator()

    assert nav._link_candidate(
        {"href": "#table-of-contents", "is_content_anchor": True}
    ) is None
    assert nav._link_candidate(
        {
            "href": "/article#details",
            "is_cross_document_anchor": True,
            "document_href": "https://example.test/article",
        }
    ) == "https://example.test/article"
    assert nav._link_candidate({"href": "#users"}) == "#users"
    assert nav._link_candidate({"href": "#/users"}) == "#/users"
    assert nav._link_candidate({"href": "#!users"}) == "#!users"


def test_router_directive_on_button_inherits_observed_hash_routing_mode():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="https://example.test/app/#/catalog")

    assert nav._link_candidate(
        {
            "href": "/basket",
            "attrs": {"routerlink": "/basket"},
        }
    ) == "#/basket"
    # An explicit rendered href remains authoritative.
    assert nav._link_candidate(
        {
            "href": "/server-page",
            "attrs": {"href": "/server-page", "routerlink": "/client-page"},
        }
    ) == "/server-page"


@pytest.mark.asyncio
async def test_escape_dismissal_accepts_a_newly_exposed_stacked_modal(monkeypatch):
    nav = _navigator()

    class _Keyboard:
        async def press(self, key):
            assert key == "Escape"

    class _Page:
        keyboard = _Keyboard()

        async def wait_for_timeout(self, milliseconds):
            assert milliseconds == 50

    nav.engine.page = _Page()

    async def stacked_modal(_page):
        return {"active_modal": {"selector": "#under", "signature": "under"}}

    monkeypatch.setattr(
        "recon_agent.browser.spa_nav.extract_interactions",
        stacked_modal,
    )

    dismissed = await nav._dismiss_modal_with_escape(
        {"selector": "#top", "signature": "top"},
        "https://example.test/app/#/catalog",
    )

    assert dismissed is True
    assert nav.store.actions[-1].performed is True


def test_active_modal_scopes_buttons_and_prioritizes_close_control():
    nav = _navigator()
    raw = {
        "active_modal": {"selector": "#dialog", "signature": "generic-dialog"},
        "buttons": [
            {
                "selector": "#background",
                "text": "Background",
                "visible": True,
                "enabled": True,
                "in_active_modal": False,
            },
            {
                "selector": "#cta",
                "text": "Get Access",
                "visible": True,
                "enabled": True,
                "in_active_modal": True,
                "is_modal_close": False,
            },
            {
                "selector": "#close",
                "text": "×",
                "visible": True,
                "enabled": True,
                "in_active_modal": True,
                "is_modal_close": True,
            },
        ],
    }

    candidate = nav._next_button(raw, "https://example.test/")

    assert candidate is not None
    assert candidate[0]["selector"] == "#close"


@pytest.mark.asyncio
async def test_closed_browser_aborts_queue_instead_of_logging_every_seed():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="about:blank")
    availability = iter([True, False])
    attempted = []

    async def ensure_page():
        return next(availability)

    async def visit(url):
        attempted.append(url)
        raise RuntimeError("Target page, context or browser has been closed")

    nav.engine.ensure_page = ensure_page
    nav._visit_base = visit
    await nav.crawl(
        "https://example.test/first",
        seeds=[
            "https://example.test/second",
            "https://example.test/third",
        ],
    )

    assert attempted == ["https://example.test/first"]
    assert nav._abort_crawl is True
    assert len(nav.store.actions) == 1
    assert nav.store.actions[0].reason == "browser/page closed; crawl stopped"


@pytest.mark.asyncio
async def test_navigation_error_is_logged_and_does_not_abort_remaining_queue():
    nav = _navigator()
    nav.engine.page = SimpleNamespace(url="about:blank")
    attempted = []

    async def visit(url):
        attempted.append(url)
        if url.endswith("/broken"):
            raise RuntimeError("simulated navigation failure")
        nav.engine.page.url = url

    async def explore(base_state, depth):
        return []

    nav._visit_base = visit
    nav._explore_current = explore
    await nav.crawl(
        "https://example.test/broken",
        seeds=[
            "https://example.test/public-key.asc",
            "https://example.test/working",
        ],
    )

    assert attempted == [
        "https://example.test/broken",
        "https://example.test/working",
    ]
    assert nav._pages_visited == 1
    assert nav.store.actions[-1].performed is False
    assert nav.store.actions[-1].reason == "navigation error: RuntimeError"
