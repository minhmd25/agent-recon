"""Tests for LLMClient credential/endpoint resolution (no real network)."""

import json

import httpx
import pytest

from recon_agent.agent.client import LLMClient
from recon_agent.config import BudgetConfig, LLMConfig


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


def test_openai_compatible_reads_dotenv_secret_file(tmp_path, monkeypatch, budget):
    _clear(monkeypatch)
    secret = tmp_path / ".env.recon"
    secret.write_text("RECON_TEST_KEY=local-test-token\n", encoding="utf-8")
    config = LLMConfig(
        provider="openai-compatible",
        api_key_env="RECON_TEST_KEY",
        api_key_file=str(secret),
        auth_style="bearer",
    )
    client = LLMClient(config, budget)

    assert client.enabled is True
    assert client._resolve_credential() == ("bearer", "local-test-token")


@pytest.mark.asyncio
async def test_openai_compatible_forced_tool_output_and_usage(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_TEST_KEY", "test-token")
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "emit",
                                        "arguments": '{"category":"auth"}',
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    config = LLMConfig(
        provider="openai-compatible",
        base_url="http://llm.test/v1/",
        model="test-model",
        api_key_env="OPENAI_TEST_KEY",
    )
    client = LLMClient(config, budget)
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    schema = {
        "type": "object",
        "properties": {"category": {"type": "string"}},
        "required": ["category"],
    }

    result = await client.complete_json("system", "user", schema, label="test")
    await client.close()

    assert result == {"category": "auth"}
    assert seen[0]["model"] == "test-model"
    assert seen[0]["tool_choice"]["function"]["name"] == "emit"
    assert client.calls == 1
    assert client.request_attempts == 1
    assert client.tokens_used == 18
    assert client.failures == 0


@pytest.mark.asyncio
async def test_openai_compatible_retries_transient_status(monkeypatch, budget):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_TEST_KEY", "test-token")
    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"arguments": '{"value":"ok"}'}}
                            ]
                        }
                    }
                ]
            },
        )

    config = LLMConfig(
        provider="openai",
        base_url="http://llm.test/v1",
        api_key_env="OPENAI_TEST_KEY",
        max_retries=1,
    )
    client = LLMClient(config, budget)
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }

    assert await client.complete_json("s", "u", schema) == {"value": "ok"}
    await client.close()
    assert client.request_attempts == 2
