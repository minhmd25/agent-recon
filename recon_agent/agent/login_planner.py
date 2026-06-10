"""UC2b — Agent login planner (plan KE_HOACH §A).

The deterministic login path in browser/auth.py only knows how to fill one
username + one password and click submit. Real logins are messier: a tenant /
company `<select>`, a domain or customer-code field, a "Next" button that
reveals the password on a second screen, etc. Those break the fixed heuristics.

This module is the *intelligence* for those cases, kept strictly to the hybrid
philosophy of the project: the LLM never sees raw DOM or a screenshot — it gets a
**compact structured descriptor** of the login controls (already extracted by
dom_extract.DOM_EXTRACT_JS) plus the credential *keys* available, and returns an
ordered **action plan** that Playwright executes deterministically:

    [ {"action": "fill",   "selector": "#user", "value": "<username>"},
      {"action": "select", "selector": "#tenant", "value": "Công ty A"},
      {"action": "click",  "selector": "button[type=submit]"} ]

It can also signal `blocked=true` when the page needs something we cannot supply
(MFA/OTP, an image CAPTCHA) so the caller stops instead of submitting garbage.

Login runs once per scan, so the token cost here is negligible against the value
of not losing the entire authenticated crawl — this is exactly the low-frequency
/ high-value spot where the agent earns its keep.
"""

from __future__ import annotations

from ..logsetup import get_logger
from .client import LLMClient

log = get_logger(__name__)

# Actions the executor in browser/auth.py knows how to perform.
_VALID_ACTIONS = ("fill", "select", "click", "press")

# Field control types worth describing to the planner. We skip pure layout/noise.
_DESCRIBE_FIELD_KEYS = (
    "tag",
    "type",
    "name",
    "id",
    "placeholder",
    "label",
    "role",
    "required",
)

# Output schema: an ordered action list + an optional "blocked" escape hatch.
_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "description": "Ordered steps to log in, executed top to bottom.",
            "items": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(_VALID_ACTIONS),
                        "description": (
                            "fill=type text; select=choose an option in a "
                            "<select>/dropdown; click=click a button; "
                            "press=press a key (value names the key, default Enter)."
                        ),
                    },
                    "selector": {
                        "type": "string",
                        "description": "CSS selector of the target control (from the descriptor).",
                    },
                    "value": {
                        "type": "string",
                        "description": (
                            "Value to fill / option to select / key to press. "
                            "Use the provided credential values verbatim."
                        ),
                    },
                },
                "required": ["action", "selector"],
            },
        },
        "blocked": {
            "type": "boolean",
            "description": "true if login cannot proceed (MFA/OTP, image CAPTCHA, missing credential).",
        },
        "blocked_reason": {
            "type": "string",
            "description": "Short reason when blocked is true.",
        },
    },
    "required": ["actions"],
}


def _compact_field(field: dict) -> dict:
    """Strip a DOM field descriptor down to what the planner needs."""
    out = {k: field.get(k) for k in _DESCRIBE_FIELD_KEYS if field.get(k)}
    sel = field.get("selector")
    if sel:
        out["selector"] = sel
    opts = field.get("options")
    if opts:
        # Cap option lists so a giant <select> can't blow the prompt budget.
        out["options"] = [str(o) for o in opts][:40]
    return out


def _login_controls(structured: dict) -> tuple[list[dict], list[dict]]:
    """Pull the fillable controls + candidate submit buttons from a DOM blob.

    `structured` is the dict returned by dom_extract.extract_interactions
    (keys: links/forms/buttons/inputs/...). We prefer fields declared inside a
    form, then fall back to standalone inputs, deduping by selector.
    """
    fields: list[dict] = []
    seen: set[str] = set()

    def _add(field: dict) -> None:
        if not field or not field.get("selector"):
            return
        if str(field.get("type", "")).lower() in {"hidden", "submit", "button", "reset", "image"}:
            return
        sel = str(field["selector"])
        if sel in seen:
            return
        seen.add(sel)
        fields.append(_compact_field(field))

    for form in structured.get("forms", []) or []:
        for f in form.get("fields", []) or []:
            _add(f)
    for f in structured.get("inputs", []) or []:
        _add(f)

    buttons = []
    for b in structured.get("buttons", []) or []:
        sel = b.get("selector")
        if not sel:
            continue
        buttons.append(
            {
                "text": (b.get("text") or b.get("aria") or "")[:80],
                "type": b.get("type") or "",
                "selector": sel,
            }
        )
    return fields, buttons


async def plan_login(
    structured: dict,
    creds: dict[str, str],
    client: LLMClient,
    prev_attempt: str | None = None,
) -> dict:
    """Ask the model for an ordered login action plan.

    Returns a dict {actions: [...], blocked: bool, blocked_reason: str}. On any
    failure (LLM disabled, budget exhausted, parse error) returns an empty plan
    so the caller can fall back to the deterministic path without crashing.
    """
    empty: dict = {"actions": [], "blocked": False, "blocked_reason": ""}
    if not client.enabled:
        return empty

    fields, buttons = _login_controls(structured)
    if not fields and not buttons:
        return empty

    # We pass credential KEYS and values; the model maps keys onto controls.
    # Password value is included because it must actually be typed, but the plan
    # the model returns is executed locally and never logged with its values.
    cred_lines = {k: v for k, v in creds.items() if v}

    system = (
        "You drive a login form during an AUTHORIZED recon scan. You are given a "
        "structured description of the login controls (never raw HTML) and the "
        "credential values available. Return an ordered list of actions that "
        "Playwright will execute to authenticate: fill the username/password, set "
        "any tenant/company/domain dropdown or extra field from the credentials, "
        "and click the submit/login/next button. Only use selectors that appear "
        "in the descriptor. For a <select>/dropdown, the value must be one of its "
        "listed options (match by visible text or value). If the form needs a "
        "second factor you cannot supply (OTP/MFA, an image CAPTCHA) or a required "
        "credential is missing, set blocked=true with a short blocked_reason and "
        "return no actions."
    )
    parts = [
        f"Credentials available (key: value): {cred_lines}",
        f"Fillable controls: {fields}",
        f"Candidate buttons: {buttons}",
    ]
    if prev_attempt:
        parts.append(
            "A previous attempt already ran these actions but login is not "
            f"confirmed yet — this may be a later step of a multi-step login: {prev_attempt}"
        )
    user = "\n".join(parts)

    result = await client.complete_json(system, user, _PLAN_SCHEMA, label="login_plan")
    if not result:
        return empty

    raw_actions = result.get("actions")
    actions: list[dict] = []
    if isinstance(raw_actions, list):
        for a in raw_actions:
            if not isinstance(a, dict):
                continue
            action = str(a.get("action", "")).lower()
            selector = str(a.get("selector", "") or "")
            if action not in _VALID_ACTIONS or not selector:
                continue
            actions.append(
                {"action": action, "selector": selector, "value": str(a.get("value", "") or "")}
            )

    return {
        "actions": actions,
        "blocked": bool(result.get("blocked")),
        "blocked_reason": str(result.get("blocked_reason") or ""),
    }
