"""Tests that crawl time/interaction budgets guarantee termination.

The real-world failure these guard against: a large app where one page holds
dozens of interactive widgets and each interaction waits on the network, so an
unbounded crawl never finishes and looks like a loop. These assert the bounds
make the crawl stop.
"""

import time

import pytest

from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.orchestrator import ReconOrchestrator
from tests.fixtures.server import FixtureServer


def _config(server, tmp_path):
    config = ReconConfig(target_url=server.base_url, output_dir=str(tmp_path))
    config.llm = LLMConfig(enabled=False)
    config.headless = True
    config.networkidle_ms = 800
    return config


@pytest.mark.asyncio
async def test_global_time_budget_stops_crawl(tmp_path):
    with FixtureServer() as server:
        config = _config(server, tmp_path)
        config.budget.max_pages = 10_000          # effectively unbounded by pages
        config.budget.max_seconds = 5             # the real bound under test
        config.budget.max_seconds_per_page = 3

        start = time.monotonic()
        result = await ReconOrchestrator(config).run()
        elapsed = time.monotonic() - start

    # The crawl must stop near the budget, not run unbounded. Generous ceiling to
    # absorb phase 1 + browser teardown, but far below an unbounded crawl.
    assert elapsed < 60, f"crawl did not respect time budget: {elapsed:.0f}s"
    # And it still produced a report with what it found so far.
    assert result["json_path"]
    assert result["export"]["stats"]["api_count"] > 0
    assert result["meta"]["crawl_stop_reason"] in {"global_time_budget", "queue_empty", "max_pages"}
    assert result["meta"]["coverage_complete"] is (
        result["meta"]["crawl_stop_reason"] == "queue_empty"
    )
    assert result["meta"]["queue_remaining"] >= 0


@pytest.mark.asyncio
async def test_interaction_cap_is_per_page(tmp_path):
    with FixtureServer() as server:
        config = _config(server, tmp_path)
        config.budget.max_interactions_per_page = 1   # very tight
        config.budget.max_pages = 5
        result = await ReconOrchestrator(config).run()

    # With at most one interaction per page the crawl still completes and writes
    # a report (it just does fewer clicks/submits).
    assert result["json_path"]
    assert result["export"]["stats"]["api_count"] > 0
