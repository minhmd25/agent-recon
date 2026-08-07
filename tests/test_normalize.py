"""Test-first spec for the normalization engine (plan §7).

This is the hard core: if URL templating is wrong, the crawl never converges
(calendar / faceted-search / session-id traps) or it over-collapses and loses
real distinct endpoints. These cases are the contract.
"""

import pytest

from recon_agent.store.normalize import (
    has_repeating_segments,
    is_static_asset,
    normalize_url,
    template_path,
)


class TestTemplatePath:
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("/api/users/1", "/api/users/{id}"),
            ("/api/users/12345", "/api/users/{id}"),
            ("/user/1/posts/42", "/user/{id}/posts/{id}"),
            # UUID
            (
                "/orders/550e8400-e29b-41d4-a716-446655440000",
                "/orders/{uuid}",
            ),
            # long hex hash
            ("/files/a1b2c3d4e5f6a7b8c9d0", "/files/{hash}"),
            # ISO date (calendar trap)
            ("/events/2024-05-17", "/events/{date}"),
            ("/archive/2024-05-17/list", "/archive/{date}/list"),
            # plain literals are preserved
            ("/api/users/list", "/api/users/list"),
            ("/dashboard/settings", "/dashboard/settings"),
            # root
            ("/", "/"),
            ("", "/"),
        ],
    )
    def test_segment_templating(self, path, expected):
        assert template_path(path) == expected

    def test_slug_collapse_on_many_siblings(self):
        # Article slugs: many distinct values at the same position => {slug}.
        siblings = [f"/post/{s}" for s in
                    ["hello-world", "my-trip", "review-x", "tips-2024",
                     "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]]
        templates = {template_path(p, sibling_counts={2: 15}) for p in siblings}
        assert templates == {"/post/{slug}"}

    def test_slug_not_collapsed_when_few_siblings(self):
        # Only 2 distinct values => keep literal (likely real route names).
        assert template_path("/menu/food", sibling_counts={2: 2}) == "/menu/food"
        assert template_path("/menu/drink", sibling_counts={2: 2}) == "/menu/drink"

    def test_intermediate_namespace_not_collapsed(self):
        # A busy namespace (/api/v1/dashboard/.., /api/v1/users/..) has many
        # distinct values at an INTERMEDIATE position, but those are resource
        # namespaces, not a parameter. Must stay literal.
        # position 3 = the segment after /api/v1 ; it is NOT the leaf here.
        assert template_path(
            "/api/v1/dashboard/stats", sibling_counts={3: 20}
        ) == "/api/v1/dashboard/stats"
        assert template_path(
            "/api/v1/users/list", sibling_counts={3: 20}
        ) == "/api/v1/users/list"

    def test_leaf_slug_still_collapses(self):
        # When the high-cardinality position IS the leaf, collapse it.
        out = {template_path(f"/posts/{s}", sibling_counts={2: 30})
               for s in ("a-b", "c-d", "e-f")}
        assert out == {"/posts/{slug}"}

    def test_structural_namespace_is_protected_without_route_vocabulary(self):
        assert template_path(
            "/protocol/events",
            sibling_counts={2: 50},
            protected_positions={2},
        ) == "/protocol/events"
        assert template_path(
            "/x/y/notifications",
            sibling_counts={3: 50},
            protected_positions={3},
        ) == "/x/y/notifications"
        assert template_path(
            "/x/posts/hello-world", sibling_counts={3: 50}
        ) == "/x/posts/{slug}"


class TestNormalizeUrl:
    def test_strips_fragment_for_normal_url(self):
        assert normalize_url("https://x.io/a#section") == "https://x.io/a"

    def test_keeps_hash_route_for_spa(self):
        # Hash-routing SPA: the fragment IS the route, must be kept.
        out = normalize_url("https://x.io/#/settings/profile", spa_hash_routing=True)
        assert "#/settings/profile" in out or out.endswith("#/settings/profile")

    @pytest.mark.parametrize("fragment", ["dashboard", "users", "!users", "!/users"])
    def test_keeps_all_common_hash_route_styles_for_spa(self, fragment):
        out = normalize_url(f"https://x.io/app#{fragment}", spa_hash_routing=True)
        assert out.endswith(f"#{fragment}")

    def test_sorts_query_keys(self):
        a = normalize_url("https://x.io/s?b=2&a=1")
        b = normalize_url("https://x.io/s?a=1&b=2")
        assert a == b

    def test_query_values_dropped_keys_kept(self):
        # For dedup we care about which params exist, not their values.
        out = normalize_url("https://x.io/search?q=anything&page=99",
                            drop_query_values=True)
        assert "q=" in out and "page=" in out
        assert "anything" not in out and "99" not in out

    def test_query_values_can_be_preserved_for_crawl_state(self):
        users = normalize_url("https://x.io/admin?tab=users")
        roles = normalize_url("https://x.io/admin?tab=roles")
        assert users != roles

    def test_configured_query_params_do_not_create_distinct_crawl_states(self):
        first = normalize_url(
            "https://x.io/pricing?source=nav&from=%2Fmodels&plan=pro",
            drop_query_params={"source", "from"},
        )
        second = normalize_url(
            "https://x.io/pricing?source=footer&from=%2F&plan=pro",
            drop_query_params={"source", "from"},
        )
        assert first == second == "https://x.io/pricing?plan=pro"

    def test_templates_path_segments(self):
        out = normalize_url("https://x.io/api/users/42")
        assert out == "https://x.io/api/users/{id}"

    def test_collapses_trailing_slash(self):
        assert normalize_url("https://x.io/a/") == normalize_url("https://x.io/a")

    def test_session_id_in_path_collapses(self):
        # ;jsessionid and long hex tokens must not explode the crawl.
        out = normalize_url("https://x.io/app/9f8e7d6c5b4a3f2e1d0c9b8a")
        assert out == "https://x.io/app/{hash}"


class TestStaticAndTraps:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://x.io/app.js", True),
            ("https://x.io/style.css", True),
            ("https://x.io/logo.png", True),
            ("https://x.io/font.woff2", True),
            ("https://x.io/public-key.asc", True),
            ("https://x.io/archive.pgp", True),
            ("https://x.io/report.docx", True),
            ("https://x.io/api/users", False),
            ("https://x.io/page", False),
        ],
    )
    def test_is_static_asset(self, url, expected):
        assert is_static_asset(url) is expected

    def test_detects_repeating_segments(self):
        assert has_repeating_segments("/a/b/a/b/a/b") is True
        assert has_repeating_segments("/shop/shop/shop") is True
        assert has_repeating_segments("/a/b/c/d") is False
        assert has_repeating_segments("/api/users/1") is False
