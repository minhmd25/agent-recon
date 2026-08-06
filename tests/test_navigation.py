"""Focused crawl-target resolution and convergence tests."""

from types import SimpleNamespace

import pytest

from recon_agent.browser.spa_nav import SpaNavigator
from recon_agent.config import ReconConfig
from recon_agent.safety.rate_limit import RateLimiter
from recon_agent.safety.scope import ScopeGuard
from recon_agent.store.endpoint_store import EndpointStore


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


def test_navigation_filters_scope_robots_assets_and_traps():
    nav = _navigator(respect_robots=True)
    nav.engine.scope.set_robots("User-agent: *\nDisallow: /private\n")

    assert nav._to_navigable("https://outside.test/x", "https://example.test/") is None
    assert nav._to_navigable("/private/x", "https://example.test/") is None
    assert nav._to_navigable("/static/app.js", "https://example.test/") is None
    assert nav._to_navigable("/a/b/a/b/a/b", "https://example.test/") is None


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
