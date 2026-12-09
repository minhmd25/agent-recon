"""Orchestrator lifecycle and hard-gate tests."""

import asyncio
from types import SimpleNamespace

import pytest

from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator, _sample_sitemap_seeds


class _Engine:
    def __init__(self):
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["require_auth", "enabled"])
async def test_legacy_login_options_are_rejected_before_browser_starts(setting):
    config = ReconConfig(target_url="https://example.test/")
    if setting == "require_auth":
        config.safety.require_auth = True
    else:
        config.auth.enabled = True
    orchestrator = ReconOrchestrator(config)
    engine = _Engine()
    orchestrator.engine = engine

    with pytest.raises(ValueError, match="login is paused"):
        await orchestrator.run()

    assert engine.started is False
    assert engine.stopped is False


def test_sitemap_sampling_caps_high_cardinality_intermediate_slugs():
    urls = [
        f"https://example.test/models/model-{index}/providers" for index in range(40)
    ] + [
        "https://example.test/models/recommend/providers",
        "https://example.test/docs/api",
        "https://example.test/contact",
    ]

    selected = _sample_sitemap_seeds(
        urls, total_limit=20, per_template=3, threshold=8
    )

    model_slugs = [url for url in selected if "/models/model-" in url]
    # Sampling is vocabulary-free and stratified: the structurally unusual
    # tail value is retained without a special "recommend" exception.
    assert len(model_slugs) == 2
    assert len([url for url in selected if "/models/" in url]) == 3
    assert "https://example.test/models/recommend/providers" in selected
    assert "https://example.test/docs/api" in selected


class _RobotsEngine:
    def __init__(self, robots="User-agent: *\nDisallow: /\n"):
        self.robots = robots
        self.events = []
        self.page = SimpleNamespace(url="about:blank")

    async def start(self):
        self.events.append("start")

    async def fetch_text(self, url):
        self.events.append(("fetch", url))
        return self.robots

    async def goto(self, url):
        self.events.append(("goto", url))

    async def stop(self):
        pass


@pytest.mark.asyncio
async def test_robots_are_loaded_before_target_navigation_and_can_block_it():
    config = ReconConfig(target_url="https://example.test/")
    config.scope.respect_robots = True
    orchestrator = ReconOrchestrator(config)
    engine = _RobotsEngine()
    orchestrator.engine = engine

    await orchestrator._phase0_boot()
    await orchestrator._phase1_passive()

    assert engine.events[:2] == [
        "start",
        ("fetch", "https://example.test/robots.txt"),
    ]
    assert not any(event == ("goto", "https://example.test/") for event in engine.events)


@pytest.mark.asyncio
async def test_lazy_script_budget_counts_only_new_scripts():
    old_scripts = [f"https://example.test/{index}.js" for index in range(100)]
    lazy_script = "https://example.test/lazy-101.js"

    class _Page:
        async def evaluate(self, expression):
            if "map(s => s.src)" in expression:
                return old_scripts
            return ""

    class _ScriptEngine:
        def __init__(self):
            self.page = _Page()
            self.collector = SimpleNamespace(script_urls=[*old_scripts, lazy_script])
            self.fetched = []

        async def fetch_text(self, url):
            self.fetched.append(url)
            return "fetch('/api/from-lazy')"

    config = ReconConfig(target_url="https://example.test/")
    config.llm = LLMConfig(enabled=False)
    orchestrator = ReconOrchestrator(config)
    engine = _ScriptEngine()
    orchestrator.engine = engine
    orchestrator._scanned_script_urls.update(old_scripts)

    await orchestrator._scan_js_bundles()

    assert engine.fetched == [lazy_script]
    assert any(
        endpoint.url_template.endswith("/api/from-lazy")
        for endpoint in orchestrator.store.api_endpoints
    )


@pytest.mark.asyncio
async def test_bundle_literals_use_namespaces_learned_from_request_syntax():
    class _Page:
        async def evaluate(self, expression):
            if "map(s => s.src)" in expression:
                return []
            return (
                "fetch('/protocol/live'); "
                "const hidden='/protocol/hidden'; "
                "const unrelated='/account/page';"
            )

    class _ScriptEngine:
        page = _Page()
        collector = SimpleNamespace(script_urls=[])

        async def fetch_text(self, _url):
            return ""

    config = ReconConfig(target_url="https://example.test/")
    config.llm = LLMConfig(enabled=False)
    orchestrator = ReconOrchestrator(config)
    orchestrator.engine = _ScriptEngine()

    await orchestrator._scan_js_bundles()

    urls = {endpoint.url_template for endpoint in orchestrator.store.api_endpoints}
    assert "https://example.test/protocol/live" in urls
    assert "https://example.test/protocol/hidden" in urls
    assert "https://example.test/account/page" not in urls


@pytest.mark.asyncio
async def test_js_candidates_exclude_urls_known_to_be_documents():
    class _Page:
        async def evaluate(self, expression):
            if "map(s => s.src)" in expression:
                return []
            return "fetch('/catalog/page'); fetch('/service/data');"

    class _ScriptEngine:
        page = _Page()
        collector = SimpleNamespace(script_urls=[])

        async def fetch_text(self, _url):
            return ""

    config = ReconConfig(target_url="https://example.test/")
    config.llm = LLMConfig(enabled=False)
    orchestrator = ReconOrchestrator(config)
    orchestrator.engine = _ScriptEngine()
    orchestrator._discovered_seeds = ["https://example.test/catalog/page"]

    await orchestrator._scan_js_bundles()

    urls = {endpoint.url_template for endpoint in orchestrator.store.api_endpoints}
    assert "https://example.test/catalog/page" not in urls
    assert "https://example.test/service/data" in urls


@pytest.mark.asyncio
async def test_js_bundle_fetches_have_a_separate_time_budget():
    class _Page:
        async def evaluate(self, expression):
            if "map(s => s.src)" in expression:
                return ["https://example.test/slow.js"]
            return ""

    class _SlowEngine:
        page = _Page()
        collector = SimpleNamespace(script_urls=[])

        async def fetch_text(self, _url):
            await asyncio.sleep(1)
            return "fetch('/too-late')"

    config = ReconConfig(target_url="https://example.test/")
    config.llm = LLMConfig(enabled=False)
    config.budget.max_js_scan_seconds = 0.03
    config.budget.max_js_fetch_seconds = 0.01
    orchestrator = ReconOrchestrator(config)
    orchestrator.engine = _SlowEngine()

    started = asyncio.get_running_loop().time()
    await orchestrator._scan_js_bundles()

    assert asyncio.get_running_loop().time() - started < 0.2
    assert orchestrator.store.api_endpoints == []


@pytest.mark.asyncio
async def test_cancelled_crawl_preserves_navigator_progress(monkeypatch):
    class _CancelledNavigator:
        pages_visited = 17
        family_targets_skipped = 23
        interaction_time_budget_hits = 4
        low_yield_page_stops = 6
        stop_reason = ""

        def __init__(self, *_args, **_kwargs):
            pass

        async def crawl(self, *_args, **_kwargs):
            raise asyncio.CancelledError

    monkeypatch.setattr("recon_agent.orchestrator.SpaNavigator", _CancelledNavigator)
    orchestrator = ReconOrchestrator(ReconConfig(target_url="https://example.test/"))

    with pytest.raises(asyncio.CancelledError):
        await orchestrator._phase2_crawl()

    assert orchestrator._pages_visited == 17
    assert orchestrator._family_targets_skipped == 23
    assert orchestrator._interaction_time_budget_hits == 4
    assert orchestrator._low_yield_page_stops == 6
