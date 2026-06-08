"""UC2 — Auth page classifier.

Given the cleaned *visible text* of a page (never raw DOM — plan §0.4, §6.6),
decide what kind of authentication surface it is and how one would get past it.
This drives the crawler's auth handling: e.g. flagging a CAPTCHA so the branch
is stopped rather than blindly hammered (plan §1: detect -> flag -> stop).

Output schema (frozen by CONTRACTS.md):
    {type: login|register|oauth|mfa|captcha|none, fields: [str], strategy: str}
"""

from __future__ import annotations

from .client import LLMClient

# Cap on how much text we send — the contract specifies <=500 chars. Keeping it
# small is both a token-budget measure and a privacy measure.
_MAX_CHARS = 500

# The disabled-client fallback, also used as the shape on any failure.
_NONE_RESULT: dict = {"type": "none", "fields": [], "strategy": "llm disabled"}

_VALID_TYPES = ("login", "register", "oauth", "mfa", "captcha", "none")


def _clean(text: str) -> str:
    """Collapse whitespace and truncate to the contract's character budget."""
    cleaned = " ".join((text or "").split())
    return cleaned[:_MAX_CHARS]


async def classify_auth(visible_text: str, client: LLMClient) -> dict:
    """Classify the authentication surface described by `visible_text`.

    Returns the frozen schema dict. When the LLM client is disabled the
    deterministic `{"type": "none", ...}` fallback is returned (no call made).
    """
    if not client.enabled:
        # Copy so callers can't mutate the module-level constant.
        return dict(_NONE_RESULT)

    cleaned = _clean(visible_text)

    system = (
        "You classify the authentication surface of a web page from its visible "
        "text only. Decide the single best `type`, list the credential/input "
        "`fields` a user must supply, and give a one-line `strategy` for how an "
        "authorized tester would proceed (e.g. submit test creds, request a test "
        "account, or STOP because a CAPTCHA blocks automation)."
    )
    user = f"Page visible text:\n{cleaned}"

    schema = {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": list(_VALID_TYPES),
                "description": "The kind of auth surface.",
            },
            "fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Names of the credential/input fields involved.",
            },
            "strategy": {
                "type": "string",
                "description": "One-line plan for how a tester proceeds.",
            },
        },
        "required": ["type", "fields", "strategy"],
    }

    result = await client.complete_json(system, user, schema, label="auth_classify")
    if not result:
        # Disabled mid-flight / budget exceeded / parse error -> safe default.
        return {"type": "none", "fields": [], "strategy": "classification failed"}

    # Defensive normalisation of the model's output to the frozen shape.
    auth_type = result.get("type")
    if auth_type not in _VALID_TYPES:
        auth_type = "none"
    raw_fields = result.get("fields") or []
    fields = [str(f) for f in raw_fields] if isinstance(raw_fields, list) else []
    strategy = str(result.get("strategy") or "")

    return {"type": auth_type, "fields": fields, "strategy": strategy}
