"""Orchestrator lifecycle and hard-gate tests."""

import asyncio
from types import SimpleNamespace

import pytest

from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator, _sample_sitemap_seeds
from recon_agent.store.models import FormSpec


class _Engine:
    def __init__(self):
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True


@pytest.mark.asyncio
async def test_require_auth_aborts_and_closes_engine_before_crawl():
    config = ReconConfig(target_url="https://example.test/")
    config.safety.require_auth = True
    orchestrator = ReconOrchestrator(config)
    engine = _Engine()
    orchestrator.engine = engine

    with pytest.raises(RuntimeError, match="authentication is required"):
        await orchestrator.run()

    assert engine.started is True
    assert engine.stopped is True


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
async def test_form_submission_dedup_is_scoped_to_crawl_route():
    config = ReconConfig(target_url="https://example.test/")
    config.llm = LLMConfig(enabled=False)
    orchestrator = ReconOrchestrator(config)
    orchestrator.engine.page = SimpleNamespace(url="https://example.test/users")
    submitted_routes = []

    async def record_submit(form, values):
        submitted_routes.append(dict(values))
        form.submitted = True

    orchestrator._submit_form = record_submit
    form = FormSpec(
        action="https://example.test/search",
        method="get",
        fields=[{"tag": "input", "type": "search", "name": "q"}],
        ui_selector="#search",
    )

    await orchestrator._handle_form(form, "https://example.test/users")
    await orchestrator._handle_form(form, "https://example.test/orders")
    await orchestrator._handle_form(form, "https://example.test/orders")
    changed_form = FormSpec(
        action="https://example.test/export",
        method="get",
        fields=[{"tag": "input", "type": "search", "name": "q"}],
        ui_selector="#search",
    )
    await orchestrator._handle_form(changed_form, "https://example.test/orders")

    assert len(submitted_routes) == 3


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


class _Control:
    def __init__(self):
        self.calls = []

    async def fill(self, value):
        self.calls.append(("fill", value))

    async def check(self):
        self.calls.append(("check",))

    async def uncheck(self):
        self.calls.append(("uncheck",))

    async def select_option(self, value):
        self.calls.append(("select_option", value))

    async def set_input_files(self, value):
        self.calls.append(("set_input_files", value))


class _SubmitButton(_Control):
    def __init__(self, page, emit_request):
        super().__init__()
        self.page = page
        self.emit_request = emit_request

    async def click(self, timeout):
        self.calls.append(("click", timeout))
        if self.emit_request:
            self.page.emit_request("https://example.test/api/forms")


class _FormRoot:
    def __init__(self, controls, button):
        self.controls = controls
        self.button = button

    async def query_selector(self, selector):
        if selector.startswith("button"):
            return self.button
        for name, control in self.controls.items():
            if f'[name="{name}"]' in selector:
                return control
        return None


class _Keyboard:
    async def press(self, key):
        pass


class _FormPage:
    def __init__(self, *, emit_request=True):
        self.handlers = []
        self.controls = {name: _Control() for name in ("title", "active", "role", "tier", "file")}
        self.button = _SubmitButton(self, emit_request)
        self.root = _FormRoot(self.controls, self.button)
        self.keyboard = _Keyboard()

    async def query_selector(self, selector):
        return self.root if selector == "#complex" else None

    def on(self, event, handler):
        if event == "request":
            self.handlers.append(handler)

    def remove_listener(self, event, handler):
        if event == "request":
            self.handlers.remove(handler)

    def emit_request(self, url):
        for handler in list(self.handlers):
            handler(SimpleNamespace(url=url))


class _FormEngine:
    def __init__(self, page):
        self.page = page

    async def wait_settled(self):
        pass


def _complex_form():
    return FormSpec(
        action="https://example.test/api/forms",
        method="post",
        ui_selector="#complex",
        fields=[
            {"tag": "input", "type": "text", "name": "title"},
            {"tag": "input", "type": "checkbox", "name": "active"},
            {"tag": "select", "type": "select", "name": "role"},
            {"tag": "input", "type": "radio", "name": "tier"},
            {"tag": "input", "type": "file", "name": "file"},
        ],
    )


@pytest.mark.asyncio
async def test_submit_form_uses_control_specific_operations_and_confirms_request():
    orchestrator = ReconOrchestrator(ReconConfig(target_url="https://example.test/"))
    page = _FormPage(emit_request=True)
    orchestrator.engine = _FormEngine(page)
    form = _complex_form()

    await orchestrator._submit_form(
        form,
        {"title": "test", "active": "on", "role": "admin", "tier": "pro", "file": "x"},
    )

    assert page.controls["title"].calls == [("fill", "test")]
    assert page.controls["active"].calls == [("check",)]
    assert page.controls["role"].calls == [("select_option", "admin")]
    assert page.controls["tier"].calls == [("check",)]
    upload = page.controls["file"].calls[0]
    assert upload[0] == "set_input_files"
    assert upload[1]["name"] == "recon-upload.txt"
    assert form.submitted is True
    assert form.skip_reason is None


@pytest.mark.asyncio
async def test_submit_form_is_not_marked_submitted_without_network_request():
    orchestrator = ReconOrchestrator(ReconConfig(target_url="https://example.test/"))
    page = _FormPage(emit_request=False)
    orchestrator.engine = _FormEngine(page)
    form = _complex_form()

    await orchestrator._submit_form(form, {"title": "test"})

    assert form.submitted is False
    assert form.skip_reason == "submit produced no network request"
    assert orchestrator.store.actions[-1].performed is False


@pytest.mark.asyncio
async def test_synthetic_input_request_is_observed_without_clicking_nearby_button():
    orchestrator = ReconOrchestrator(ReconConfig(target_url="https://example.test/"))
    page = _FormPage(emit_request=False)

    class _ReactiveControl(_Control):
        async def fill(self, value):
            await super().fill(value)
            page.emit_request("https://example.test/api/filter?q=test")

    page.controls["title"] = _ReactiveControl()
    page.root.controls = page.controls
    orchestrator.engine = _FormEngine(page)
    form = FormSpec(
        action="https://example.test/catalog",
        method="unknown",
        ui_selector="#complex",
        submit_selector="button[type='button']",
        synthetic=True,
        fields=[{"tag": "input", "type": "text", "name": "title"}],
    )

    await orchestrator._submit_form(form, {"title": "test"})

    assert form.submitted is True
    assert form.skip_reason is None
    assert page.button.calls == []


@pytest.mark.asyncio
async def test_custom_button_combobox_selects_first_aria_option_before_submit():
    orchestrator = ReconOrchestrator(ReconConfig(target_url="https://example.test/"))

    class _Clickable(_Control):
        async def click(self, timeout=None):
            self.calls.append(("click", timeout))

        async def press(self, key):
            self.calls.append(("press", key))

    class _ComboPage(_FormPage):
        def __init__(self):
            super().__init__(emit_request=True)
            self.combo = _Clickable()
            self.option = _Clickable()
            self.controls["choice"] = self.combo
            self.root.controls = self.controls

        async def query_selector(self, selector):
            if '[role="option"]' in selector:
                return self.option
            return await super().query_selector(selector)

    page = _ComboPage()
    orchestrator.engine = _FormEngine(page)
    form = FormSpec(
        action="https://example.test/api/run",
        method="post",
        ui_selector="#complex",
        fields=[
            {"tag": "button", "type": "combobox", "name": "choice", "aria_controls": "opts"}
        ],
    )

    await orchestrator._submit_form(form, {"choice": "first"})

    assert page.combo.calls == [("click", None)]
    assert page.option.calls == [("click", None)]
    assert form.submitted is True
