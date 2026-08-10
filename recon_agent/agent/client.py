"""LLMClient — the single, budget-aware gateway to the language model (plan §6.7).

The whole agent layer talks to the model through `complete_json()`, which always
returns structured JSON (or None) — never free text we have to parse by hand
(plan §6.7). Structured output is enforced via *forced tool use*: we hand the
model exactly one tool whose `input_schema` IS the caller's schema and force it
to call that tool, then read the tool_use block's `.input`. This is the
recommended way to get schema-shaped output from Claude.

Two providers:
  - "anthropic": real calls via anthropic.AsyncAnthropic (model claude-opus-4-8;
    confirmed via the claude-api skill). Opus 4.8 rejects temperature/top_p/top_k
    and budget_tokens, so we send none of them.
  - "fake": a deterministic stub derived purely from the schema, for offline
    tests — no network, no API key. string->"test", integer->1, number->1,
    boolean->False, array->[], object->{props...}.

Budget (plan §5.4): calls and real token usage are tracked and checked against
BudgetConfig. Budget is convergence, not safety — when it's exhausted the LLM
branch stops but the deterministic crawl still produces a full report.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx

from ..config import BudgetConfig, LLMConfig
from ..logsetup import get_logger

# The structured-output tool is forced; this is its (arbitrary, stable) name.
_TOOL_NAME = "emit"
_OPENAI_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}

log = get_logger("llm")


class LLMClient:
    """Budget-aware, provider-agnostic JSON completion client."""

    def __init__(self, llm_config: LLMConfig, budget: BudgetConfig):
        self.llm_config = llm_config
        self.budget = budget
        self._calls = 0
        self._tokens = 0
        self._request_attempts = 0
        self._failures = 0
        self._last_error: str | None = None
        # Lazily-created anthropic.AsyncAnthropic instance (only for the real
        # provider, and only once we actually make a call).
        self._client = None
        self._http_client: httpx.AsyncClient | None = None

    # ---- counters ------------------------------------------------------------

    @property
    def calls(self) -> int:
        """Number of completion attempts made (incremented on every call)."""
        return self._calls

    @property
    def tokens_used(self) -> int:
        """Real input+output tokens consumed across all calls."""
        return self._tokens

    @property
    def request_attempts(self) -> int:
        return self._request_attempts

    @property
    def failures(self) -> int:
        return self._failures

    @property
    def last_error(self) -> str | None:
        return self._last_error

    # ---- enablement / budget -------------------------------------------------

    @property
    def enabled(self) -> bool:
        """Whether the client can actually do work.

        False if the config disables the LLM, or — for the anthropic provider —
        if no credential is present. A credential is either an x-api-key (from
        api_key_env) or a bearer token (from auth_token_env) — a relay typically
        uses the latter. The "fake" provider needs no key.
        """
        if not self.llm_config.enabled:
            return False
        if self.llm_config.provider == "anthropic" or (
            self.llm_config.provider in _OPENAI_PROVIDERS
        ):
            return bool(self._resolve_credential()[1])
        return self.llm_config.provider == "fake"

    def _credential_from_file(self) -> str | None:
        path = self.llm_config.api_key_file
        if not path:
            return None
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not text:
            return None
        if "=" not in text:
            return text
        values: dict[str, str] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
        return values.get(self.llm_config.api_key_env)

    def _resolve_credential(self) -> tuple[str, str | None]:
        """Return (style, token) for auth.

        style is "x-api-key" or "bearer"; token is the resolved secret or None.
        Honors auth_style: "x-api-key" / "bearer" force a source; "auto" prefers
        an x-api-key and falls back to a bearer token.
        """
        api_key = os.environ.get(
            self.llm_config.api_key_env
        ) or self._credential_from_file()
        bearer = os.environ.get(self.llm_config.auth_token_env)
        style = self.llm_config.auth_style
        if style == "x-api-key":
            return "x-api-key", api_key
        if style == "bearer":
            return "bearer", bearer or api_key
        if self.llm_config.provider in _OPENAI_PROVIDERS:
            return "bearer", api_key or bearer
        # auto: x-api-key wins if present, else bearer.
        if api_key:
            return "x-api-key", api_key
        return "bearer", bearer

    def _resolve_base_url(self) -> str | None:
        """Custom endpoint from config.base_url, else the env var, else None."""
        return self.llm_config.base_url or os.environ.get(self.llm_config.base_url_env)

    def budget_exceeded(self) -> bool:
        """True once we've hit the call or token ceiling (plan §5.4)."""
        return (
            self._calls >= self.budget.max_llm_calls
            or self._tokens >= self.budget.max_llm_tokens
        )

    # ---- the one entry point -------------------------------------------------

    async def complete_json(
        self, system: str, user: str, schema: dict, label: str = ""
    ) -> dict | None:
        """Return a JSON object matching `schema`, or None.

        Returns None (and makes no model call) if the client is disabled or the
        budget is already exhausted. Otherwise dispatches to the configured
        provider. Always increments `self._calls`; the real provider also adds
        the response's input+output tokens to `self._tokens`. Any error during a
        real call is swallowed and returns None so the deterministic crawl
        continues uninterrupted.

        `label` is a free-form tag for the call site (e.g. "form_filler"); it is
        only used for diagnostics and does not affect the request.
        """
        if not self.enabled or self.budget_exceeded():
            return None

        # Count the attempt regardless of provider or outcome.
        self._calls += 1

        if self.llm_config.provider == "fake":
            return _stub_from_schema(schema)

        if self.llm_config.provider == "anthropic":
            return await self._complete_anthropic(system, user, schema)

        if self.llm_config.provider in _OPENAI_PROVIDERS:
            return await self._complete_openai_compatible(system, user, schema, label)

        # Unknown provider — treat like disabled (no work, no crash).
        return None

    async def close(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    # ---- anthropic provider --------------------------------------------------

    def _ensure_client(self):
        """Create (once) and return the AsyncAnthropic client.

        Supports a custom Anthropic-compatible endpoint (base_url) and either
        auth style: x-api-key (api_key=) or bearer (auth_token=). A local relay
        such as http://localhost:20128/v1 typically wants base_url + bearer.
        """
        if self._client is None:
            import anthropic

            kwargs: dict = {}
            base_url = self._resolve_base_url()
            if base_url:
                kwargs["base_url"] = base_url
            style, token = self._resolve_credential()
            if style == "bearer":
                # auth_token => Authorization: Bearer <token>. The SDK still
                # wants a non-empty api_key slot, so give it a placeholder.
                kwargs["auth_token"] = token
                kwargs["api_key"] = "placeholder-unused"
            else:
                kwargs["api_key"] = token
            self._client = anthropic.AsyncAnthropic(**kwargs)
        return self._client

    async def _complete_anthropic(
        self, system: str, user: str, schema: dict
    ) -> dict | None:
        """Force structured output via a single tool whose input_schema==schema.

        We register one tool, force the model to call it (tool_choice), and read
        the tool_use block's `.input` as our JSON object. Token usage is tracked
        even when the response shape is unexpected.
        """
        client = self._ensure_client()

        # A single tool whose input_schema is exactly the caller's schema. The
        # model is forced to call it, so its `input` is our structured result.
        tool = {
            "name": _TOOL_NAME,
            "description": "Return the result as structured JSON.",
            "input_schema": schema,
        }

        try:
            # NOTE: Opus 4.8 rejects temperature/top_p/top_k and budget_tokens —
            # none are sent. max_tokens is the per-call ceiling from config.
            self._request_attempts += 1
            response = await client.messages.create(
                model=self.llm_config.model,
                max_tokens=self.llm_config.max_tokens_per_call,
                system=system,
                messages=[{"role": "user", "content": user}],
                tools=[tool],
                tool_choice={"type": "tool", "name": _TOOL_NAME},
            )
        except Exception as exc:
            # Network/auth/rate-limit/etc — degrade gracefully to deterministic.
            self._record_failure(type(exc).__name__)
            return None

        # Track real token usage (input + output) against the budget.
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._tokens += (getattr(usage, "input_tokens", 0) or 0) + (
                getattr(usage, "output_tokens", 0) or 0
            )

        # Pull the forced tool_use block's input — that is our JSON object.
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) == "tool_use":
                data = getattr(block, "input", None)
                if isinstance(data, dict) and _json_schema_matches(data, schema):
                    return data
                self._record_failure("schema validation failed")
                return None

        # Model didn't emit a tool_use block (shouldn't happen when forced).
        self._record_failure("missing tool output")
        return None

    def _record_failure(self, reason: str, label: str = "") -> None:
        self._failures += 1
        self._last_error = reason
        suffix = f" ({label})" if label else ""
        log.warning("LLM request failed%s: %s", suffix, reason)

    async def _complete_openai_compatible(
        self, system: str, user: str, schema: dict, label: str
    ) -> dict | None:
        """Call an OpenAI-compatible Chat Completions endpoint with forced tools."""
        base_url = (self._resolve_base_url() or "https://api.openai.com/v1").rstrip("/")
        endpoint = base_url + "/chat/completions"
        _, token = self._resolve_credential()
        if not token:
            self._record_failure("missing credential", label)
            return None
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self.llm_config.request_timeout_seconds
            )

        payload = {
            "model": self.llm_config.model,
            "max_tokens": self.llm_config.max_tokens_per_call,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": _TOOL_NAME,
                        "description": "Return the result as structured JSON.",
                        "parameters": schema,
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": _TOOL_NAME}},
        }
        headers = {"Authorization": f"Bearer {token}"}
        attempts = self.llm_config.max_retries + 1
        for attempt in range(attempts):
            try:
                self._request_attempts += 1
                response = await self._http_client.post(
                    endpoint, headers=headers, json=payload
                )
                if response.status_code in {408, 409, 425, 429} or response.status_code >= 500:
                    if attempt + 1 < attempts:
                        await asyncio.sleep(0.25 * (2**attempt))
                        continue
                response.raise_for_status()
                body = response.json()
                usage = body.get("usage") or {}
                self._tokens += int(
                    usage.get("total_tokens")
                    or (
                        (usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                        + (
                            usage.get("completion_tokens")
                            or usage.get("output_tokens")
                            or 0
                        )
                    )
                )
                data = _openai_tool_result(body)
                if data is None:
                    raise ValueError("missing tool output")
                if not _json_schema_matches(data, schema):
                    raise ValueError("schema validation failed")
                self._last_error = None
                return data
            except (httpx.HTTPError, json.JSONDecodeError, TypeError, ValueError) as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                reason = type(exc).__name__
                if isinstance(exc, httpx.HTTPStatusError):
                    reason = f"HTTP {exc.response.status_code}"
                elif isinstance(exc, ValueError):
                    reason = str(exc)
                self._record_failure(reason, label)
                return None
        return None


def _openai_tool_result(body: dict) -> dict | None:
    """Extract a function-call argument object from Chat Completions JSON."""
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message") or {}
    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        function = (tool_calls[0] or {}).get("function") or {}
        raw = function.get("arguments")
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    # A few compatible gateways return JSON content despite forced tool choice.
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    return None


def _json_schema_matches(value, schema: dict) -> bool:
    """Validate the JSON-schema subset used by this project."""
    if not isinstance(schema, dict):
        return True
    expected = schema.get("type")
    if isinstance(expected, list):
        return any(
            _json_schema_matches(value, {**schema, "type": option})
            for option in expected
        )
    checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, int | float) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }
    if expected in checks and not checks[expected](value):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if expected == "object" and isinstance(value, dict):
        required = schema.get("required") or []
        if any(key not in value for key in required):
            return False
        properties = schema.get("properties") or {}
        for key, child in properties.items():
            if key in value and not _json_schema_matches(value[key], child):
                return False
        additional = schema.get("additionalProperties", True)
        if additional is False and any(key not in properties for key in value):
            return False
        if isinstance(additional, dict):
            for key, child_value in value.items():
                if key not in properties and not _json_schema_matches(child_value, additional):
                    return False
    if expected == "array" and isinstance(value, list) and isinstance(schema.get("items"), dict):
        return all(_json_schema_matches(item, schema["items"]) for item in value)
    return True


# ---- deterministic stub generator (fake provider) ---------------------------


def _stub_from_schema(schema: dict) -> dict:
    """Build a deterministic JSON object from a (top-level object) schema.

    Per the contract: string->"test", integer/number->1, boolean->False,
    array->[], object->recurse over its properties. The top level is always
    treated as an object so callers reliably get a dict back.
    """
    result: dict = {}
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    for key, prop in properties.items():
        result[key] = _stub_value(prop)
    return result


def _stub_value(prop: dict):
    """Deterministic placeholder value for a single JSON-schema property."""
    if not isinstance(prop, dict):
        return "test"
    ptype = prop.get("type")
    # `type` may be a list (e.g. ["string", "null"]) — take the first concrete.
    if isinstance(ptype, list):
        ptype = next((t for t in ptype if t != "null"), ptype[0] if ptype else None)
    if ptype == "string":
        return "test"
    if ptype == "integer" or ptype == "number":
        return 1
    if ptype == "boolean":
        return False
    if ptype == "array":
        return []
    if ptype == "object":
        return _stub_from_schema(prop)
    # Unknown/unspecified type — a string is the safest, most common default.
    return "test"
