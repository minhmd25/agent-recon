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
import re
import urllib.error
import urllib.request

from ..config import BudgetConfig, LLMConfig
from ..logsetup import get_logger

# The structured-output tool is forced; this is its (arbitrary, stable) name.
_TOOL_NAME = "emit"
log = get_logger(__name__)


class LLMClient:
    """Budget-aware, provider-agnostic JSON completion client."""

    def __init__(self, llm_config: LLMConfig, budget: BudgetConfig):
        self.llm_config = llm_config
        self.budget = budget
        self._calls = 0
        self._tokens = 0
        # Lazily-created anthropic.AsyncAnthropic instance (only for the real
        # provider, and only once we actually make a call).
        self._client = None

    # ---- counters ------------------------------------------------------------

    @property
    def calls(self) -> int:
        """Number of completion attempts made (incremented on every call)."""
        return self._calls

    @property
    def tokens_used(self) -> int:
        """Real input+output tokens consumed across all calls."""
        return self._tokens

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
        if self.llm_config.provider in {"anthropic", "openai"}:
            if self.llm_config.auth_style == "none":
                return True
            return bool(self._resolve_credential()[1])
        return True

    def _resolve_credential(self) -> tuple[str, str | None]:
        """Return (style, token) for auth.

        style is "x-api-key" or "bearer"; token is the resolved secret or None.
        Honors auth_style: "x-api-key" / "bearer" force a source; "auto" prefers
        an x-api-key and falls back to a bearer token.
        """
        api_key = os.environ.get(self.llm_config.api_key_env)
        bearer = os.environ.get(self.llm_config.auth_token_env)
        style = self.llm_config.auth_style
        if style == "none":
            return "none", None
        if style == "x-api-key":
            return "x-api-key", api_key
        if style == "bearer":
            return "bearer", bearer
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

        if self.llm_config.provider == "openai":
            return await self._complete_openai(system, user, schema)

        # Unknown provider — treat like disabled (no work, no crash).
        return None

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
            if style == "none":
                kwargs["api_key"] = "placeholder-unused"
            elif style == "bearer":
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
            log.warning("LLM call failed (%s): %s", type(exc).__name__, str(exc)[:200])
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
                if isinstance(data, dict):
                    return data
                return None

        # Some Anthropic-compatible relays accept the tool parameters but return
        # a normal text block instead of a tool_use block. Preserve the strong
        # tool path above, but salvage schema-shaped JSON text when available.
        text_json = _json_from_text_blocks(getattr(response, "content", []) or [])
        if text_json is not None:
            log.warning("LLM relay returned text JSON instead of forced tool output")
            return text_json

        # Model didn't emit a tool_use block (shouldn't happen when forced).
        log.warning("LLM response did not contain forced tool output")
        return None

    # ---- OpenAI-compatible provider -----------------------------------------

    async def _complete_openai(
        self, system: str, user: str, schema: dict
    ) -> dict | None:
        """Return structured JSON from OpenAI-compatible chat completions.

        Uses `/chat/completions` with `response_format=json_schema` first, then
        falls back to `response_format=json_object` for relays/models that do not
        implement strict JSON schema. This intentionally avoids adding another
        SDK dependency; many local relays only need a plain HTTP request.
        """
        base_url = (self._resolve_base_url() or "https://api.openai.com/v1").rstrip("/")
        style, token = self._resolve_credential()
        if style != "none" and not token:
            return None

        prompt = _json_mode_prompt(system, user, schema)
        payload = {
            "model": self.llm_config.model,
            "messages": [
                {"role": "system", "content": prompt[0]},
                {"role": "user", "content": prompt[1]},
            ],
            "max_tokens": self.llm_config.max_tokens_per_call,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _TOOL_NAME,
                    "schema": schema,
                    "strict": False,
                },
            },
        }
        result = await self._post_openai_json(base_url, payload, style, token)
        if result is None:
            payload["response_format"] = {"type": "json_object"}
            result = await self._post_openai_json(base_url, payload, style, token)
        return result

    async def _post_openai_json(
        self, base_url: str, payload: dict, style: str, token: str
    ) -> dict | None:
        try:
            data = await asyncio.to_thread(
                _http_post_json,
                f"{base_url}/chat/completions",
                payload,
                style,
                token or "",
            )
        except Exception as exc:
            log.warning("LLM OpenAI call failed (%s): %s", type(exc).__name__, str(exc)[:200])
            return None

        usage = data.get("usage") if isinstance(data, dict) else None
        if isinstance(usage, dict):
            self._tokens += int(usage.get("prompt_tokens") or 0) + int(
                usage.get("completion_tokens") or 0
            )

        try:
            content = data["choices"][0]["message"].get("content") or ""
        except Exception:
            log.warning("LLM OpenAI response had no choices/message content")
            return None
        parsed = _parse_json_object(content)
        if parsed is None:
            # The relay answered but not with a JSON object we can use (prose,
            # truncated by max_tokens, or a different shape). Surface a short
            # sample so a 0-mapped classification is diagnosable, not silent.
            log.warning("LLM OpenAI returned non-JSON-object content: %r",
                        (content or "")[:200])
        return parsed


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


def _json_from_text_blocks(blocks) -> dict | None:
    """Best-effort fallback for relays that return JSON as text."""
    texts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text is None and isinstance(block, dict):
            text = block.get("text")
        if text:
            texts.append(str(text))
    if not texts:
        return None
    return _parse_json_object("\n".join(texts))


def _parse_json_object(text: str) -> dict | None:
    """Parse a JSON object from plain text or a fenced JSON response."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    candidates = [cleaned]
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S | re.I)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    if "{" in cleaned and "}" in cleaned:
        candidates.append(cleaned[cleaned.find("{"): cleaned.rfind("}") + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        if isinstance(data, dict):
            return data

    # Backstop: a reply truncated by max_tokens (e.g. a long classify batch) is
    # invalid JSON but usually has many complete entries before the cut. Salvage
    # those rather than dropping the whole batch.
    salvaged = _salvage_truncated_json(cleaned)
    if isinstance(salvaged, dict):
        return salvaged
    return None


def _salvage_truncated_json(text: str) -> dict | None:
    """Recover a dict from JSON cut off mid-stream (truncated by a token limit).

    Walks the prefix tracking string/escape state and bracket depth, drops any
    trailing partial token, and closes the still-open brackets so json.loads can
    parse the complete portion. Best-effort: returns None if nothing parses.
    """
    start = text.find("{")
    if start == -1:
        return None
    s = text[start:]
    in_str = False
    escaped = False
    last_safe = -1  # index of the last array-level comma (a safe place to cut)
    stack: list[str] = []
    for i, ch in enumerate(s):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
        elif ch == "," and stack and stack[-1] == "[":
            # a comma whose immediate container is an array = clean boundary
            # BETWEEN complete elements. (A comma inside an object entry has '{'
            # on top and must NOT be a cut point, or we keep a partial entry.)
            last_safe = i  # cut BEFORE this comma
    if last_safe == -1:
        return None
    prefix = s[:last_safe]
    # close the brackets that were open at the cut, innermost first
    # (recompute the open stack for the prefix we kept)
    closers = {"{": "}", "[": "]"}
    in_str = False
    escaped = False
    open_stack: list[str] = []
    for ch in prefix:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            open_stack.append(ch)
        elif ch in "}]" and open_stack:
            open_stack.pop()
    repaired = prefix + "".join(closers[c] for c in reversed(open_stack))
    try:
        data = json.loads(repaired)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _json_mode_prompt(system: str, user: str, schema: dict) -> tuple[str, str]:
    """Prompt pair for providers that return JSON in message text."""
    schema_text = json.dumps(schema, ensure_ascii=False)
    sys = (
        f"{system}\n\n"
        "You must respond with exactly one valid JSON object and no markdown, "
        "no comments, no prose. The JSON object must match this JSON Schema:\n"
        f"{schema_text}"
    )
    return sys, user


def _http_post_json(url: str, payload: dict, style: str, token: str) -> dict:
    """Small blocking JSON POST used behind asyncio.to_thread."""
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
    }
    if style == "x-api-key":
        headers["x-api-key"] = token
    else:
        headers["authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            content_type = resp.headers.get("content-type", "")
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    if "text/event-stream" in content_type:
        return _parse_openai_sse(raw)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise RuntimeError("OpenAI response was not a JSON object")
    return data


def _parse_openai_sse(raw: str) -> dict:
    """Parse OpenAI-style SSE chat completions into a single JSON object."""
    content_parts: list[str] = []
    usage: dict | None = None
    model = ""
    completion_id = ""
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        if isinstance(chunk, dict):
            completion_id = completion_id or str(chunk.get("id") or "")
            model = model or str(chunk.get("model") or "")
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []) or []:
                delta = choice.get("delta") if isinstance(choice, dict) else None
                if isinstance(delta, dict) and delta.get("content"):
                    content_parts.append(str(delta.get("content")))
    return {
        "id": completion_id,
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(content_parts)}}],
        "usage": usage or {},
    }
