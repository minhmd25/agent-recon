"""Partial report + file log behavior for interrupted/failed runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recon_agent.browser.spa_nav import QUEUE_LOG_NAME
from recon_agent.config import LLMConfig, ReconConfig
from recon_agent.logsetup import setup_logging
from recon_agent.orchestrator import ReconOrchestrator


class _FailingAfterBoot(ReconOrchestrator):
    async def _phase0_boot(self) -> None:
        self.store.add_api("GET", self.config.target_url + "/api/ping", status=200)

    async def _phase1_passive(self) -> None:
        raise RuntimeError("synthetic phase failure")


class _StopAfterBoot(ReconOrchestrator):
    async def _phase0_boot(self) -> None:
        self.store.add_api("GET", self.config.target_url + "/api/ping", status=200)


def _config(tmp_path) -> ReconConfig:
    config = ReconConfig(
        target_url="http://example.test",
        output_dir=str(tmp_path),
    )
    config.llm = LLMConfig(enabled=False)
    return config


@pytest.mark.asyncio
async def test_failed_run_writes_partial_report_and_log(tmp_path):
    orch = _FailingAfterBoot(_config(tmp_path))
    run_dir = Path(orch.config.output_dir)
    setup_logging("debug", str(run_dir / "recon.log"))

    with pytest.raises(RuntimeError):
        await orch.run()

    assert run_dir.parent == tmp_path
    assert run_dir.name
    assert not (tmp_path / "report.json").exists()

    report_json = run_dir / "report.json"
    report_md = run_dir / "report.md"
    log_file = run_dir / "recon.log"
    queue_log = run_dir / QUEUE_LOG_NAME

    assert report_json.exists()
    assert report_md.exists()
    assert log_file.exists()
    assert queue_log.exists()

    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["meta"]["run_status"] == "failed"
    assert payload["meta"]["partial"] is True
    assert payload["meta"]["completed"] is False
    assert payload["meta"]["current_phase"] == "phase 1 passive"
    assert payload["meta"]["output_dir"] == str(run_dir)
    assert payload["meta"]["log_path"] == str(run_dir / "recon.log")
    assert payload["meta"]["queue_log_path"] == str(queue_log)
    assert payload["meta"]["error_type"] == "RuntimeError"
    assert "synthetic phase failure" in payload["meta"]["error"]
    assert payload["stats"]["api_count"] == 1
    assert json.loads(queue_log.read_text(encoding="utf-8").splitlines()[0])["event"] == "created"

    md = report_md.read_text(encoding="utf-8")
    assert "**Status:** failed" in md
    assert "synthetic phase failure" in md
    assert "recon.log" in md
    assert QUEUE_LOG_NAME in md

    log_text = log_file.read_text(encoding="utf-8")
    assert "RuntimeError: synthetic phase failure" in log_text


@pytest.mark.asyncio
async def test_stop_after_phase_marks_report_as_stopped(tmp_path):
    config = _config(tmp_path)
    config.stop_after_phase = 0

    result = await _StopAfterBoot(config).run()

    assert Path(result["json_path"]).parent.parent == tmp_path
    assert Path(result["json_path"]).name == "report.json"
    assert result["meta"]["output_dir"] == str(Path(result["json_path"]).parent)
    assert Path(result["meta"]["queue_log_path"]).exists()
    assert result["meta"]["run_status"] == "stopped"
    assert result["meta"]["partial"] is True
    assert result["meta"]["completed"] is False
    assert result["export"]["stats"]["api_count"] == 1
