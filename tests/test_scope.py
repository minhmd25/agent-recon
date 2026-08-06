"""Scope and robots enforcement contracts."""

from recon_agent.config import ScopeConfig
from recon_agent.safety.scope import ScopeGuard


def test_robots_disallow_is_enforced_only_when_enabled():
    guard = ScopeGuard(ScopeConfig(hosts=["example.test"], respect_robots=True))
    guard.set_robots("User-agent: *\nDisallow: /private\n")

    assert guard.allowed_by_robots("https://example.test/public") is True
    assert guard.allowed_by_robots("https://example.test/private/report") is False

    off = ScopeGuard(ScopeConfig(hosts=["example.test"], respect_robots=False))
    off.set_robots("User-agent: *\nDisallow: /private\n")
    assert off.allowed_by_robots("https://example.test/private/report") is True


def test_scope_rejects_sibling_domain_by_default():
    guard = ScopeGuard(ScopeConfig(hosts=["app.example.test"]))

    assert guard.in_scope("https://api.app.example.test/v1") is True
    assert guard.in_scope("https://api.example.test/v1") is False


def test_robots_multiple_agents_and_allow_precedence():
    guard = ScopeGuard(ScopeConfig(hosts=["example.test"], respect_robots=True))
    guard.set_robots(
        "User-agent: *\n"
        "User-agent: ReconBot\n"
        "Disallow: /private\n"
        "Allow: /private/public\n"
        "User-agent: OtherBot\n"
        "Disallow: /other-only\n"
    )

    assert guard.allowed_by_robots("https://example.test/private/report") is False
    assert guard.allowed_by_robots("https://example.test/private/public/info") is True
    assert guard.allowed_by_robots("https://example.test/other-only") is True


def test_robots_rules_are_isolated_per_origin():
    guard = ScopeGuard(
        ScopeConfig(
            hosts=["app.example.test", "api.example.test"],
            respect_robots=True,
        )
    )
    guard.set_robots(
        "User-agent: *\nDisallow: /private\n",
        origin="https://app.example.test",
    )
    guard.set_robots(
        "User-agent: *\nDisallow: /internal\n",
        origin="https://api.example.test",
    )

    assert not guard.allowed_by_robots("https://app.example.test/private/x")
    assert guard.allowed_by_robots("https://api.example.test/private/x")
    assert not guard.allowed_by_robots("https://api.example.test/internal/x")
    assert guard.allowed_by_robots("https://app.example.test/internal/x")
