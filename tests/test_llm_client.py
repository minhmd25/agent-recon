"""Tests for LLMClient credential/endpoint resolution (no network)."""

import pytest

from recon_agent.agent.client import LLMClient, _parse_json_object
from recon_agent.config import BudgetConfig, LLMConfig


def test_parse_json_object_complete_and_fenced():
    assert _parse_json_object('{"classes":[{"i":0,"category":"auth"}]}')["classes"][0]["category"] == "auth"
    assert _parse_json_object('```json\n{"a": 1}\n```')["a"] == 1
    assert _parse_json_object("19: /history -> user") is None   # prose, not JSON
    assert _parse_json_object("") is None


def test_parse_json_object_salvages_truncated_batch():
    """A classify reply cut off by max_tokens must keep its COMPLETE entries and
    drop the partial tail (the real relay failure: batch JSON exceeded 1024)."""
    truncated = (
        '{\n  "classes": [\n'
        '    {\n      "i": 0,\n      "category": "static"\n    },\n'
        '    {\n      "i": 1,\n      "category": "admin"\n    },\n'
        '    {\n      "i": 2, "cat'           # cut mid-entry
    )
    got = _parse_json_object(truncated)
    assert got is not None
    assert got["classes"] == [
        {"i": 0, "category": "static"},
        {"i": 1, "category": "admin"},
    ]  # partial 3rd entry dropped, not half-kept


@pytest.fixture
def budget():
    return BudgetConfig()


def _clear(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(var, raising=False)


def test_base_url_from_config_overrides_env(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://env-url/v1")
    c = LLMClient(LLMConfig(base_url="http://config-url/v1"), budget)
    assert c._resolve_base_url() == "http://config-url/v1"


def test_base_url_from_env_when_config_unset(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:20128/v1")
    c = LLMClient(LLMConfig(), budget)
    assert c._resolve_base_url() == "http://localhost:20128/v1"


def test_auto_prefers_api_key(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key123")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok456")
    c = LLMClient(LLMConfig(auth_style="auto"), budget)
    assert c._resolve_credential() == ("x-api-key", "key123")


def test_auto_falls_back_to_bearer(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok456")
    c = LLMClient(LLMConfig(auth_style="auto"), budget)
    assert c._resolve_credential() == ("bearer", "tok456")
    assert c.enabled is True


def test_bearer_style_forces_token(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key123")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok456")
    c = LLMClient(LLMConfig(auth_style="bearer"), budget)
    assert c._resolve_credential() == ("bearer", "tok456")


def test_disabled_when_no_credential(monkeypatch, budget):
    _clear(monkeypatch)
    c = LLMClient(LLMConfig(), budget)
    assert c.enabled is False


def test_no_llm_flag_disables_regardless(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok456")
    c = LLMClient(LLMConfig(enabled=False), budget)
    assert c.enabled is False


def test_fake_provider_needs_no_credential(monkeypatch, budget):
    _clear(monkeypatch)
    c = LLMClient(LLMConfig(provider="fake"), budget)
    assert c.enabled is True
