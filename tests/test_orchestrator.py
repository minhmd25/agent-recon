"""Orchestrator lifecycle and hard-gate tests."""

import pytest

from recon_agent.config import ReconConfig
from recon_agent.orchestrator import ReconOrchestrator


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
