"""Tests for crawl-queue dedup keys — the trap defense for query-value explosions.

The real failure (observed on a Moodle admin): /admin/settings.php?section=<plugin>
has hundreds of section values, and the queue treated each as a distinct target,
ballooning to ~480 entries while only ~6 pages got visited. These assert the two
keys behave so such traps stay bounded.
"""

from recon_agent.browser.spa_nav import SpaNavigator

tk = SpaNavigator._target_key
gk = SpaNavigator._template_key


class TestTargetKey:
    def test_path_ids_templated(self):
        assert tk("https://x.io/user/2/edit") == tk("https://x.io/user/5/edit")

    def test_query_values_kept_for_exact_key(self):
        # exact key keeps query values so variants can be sampled
        assert tk("https://x.io/s.php?section=a") != tk("https://x.io/s.php?section=b")

    def test_hash_routes_distinct_by_path(self):
        assert tk("https://x.io/#/post/hello") != tk("https://x.io/#/post/world")

    def test_trailing_slash_collapsed(self):
        assert tk("https://x.io/my/") == tk("https://x.io/my")


class TestTemplateKey:
    def test_query_values_collapse(self):
        # the whole point: every ?section=<plugin> shares one template key
        keys = {gk(f"https://x.io/admin/settings.php?section=s{i}") for i in range(174)}
        assert len(keys) == 1

    def test_id_listing_collapses(self):
        keys = {gk(f"https://x.io/user/profile.php?id={i}") for i in range(1000)}
        assert len(keys) == 1

    def test_different_paths_stay_distinct(self):
        assert gk("https://x.io/admin/settings.php?x=1") != gk(
            "https://x.io/admin/category.php?x=1"
        )

    def test_different_query_keys_stay_distinct(self):
        # different KEYS are different endpoints; only values collapse
        assert gk("https://x.io/s.php?section=a") != gk("https://x.io/s.php?tab=a")
