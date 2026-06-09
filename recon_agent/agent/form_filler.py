"""UC1 — Form filler: synthesise valid-looking test data for a form.

Philosophy (plan §6.6): the LLM is a guest, not the engine. Almost every form
can be filled with a deterministic heuristic (email -> test@example.com, ...) at
zero token cost. Only forms the gating layer flags as genuinely *needing*
intelligence (file uploads, unguessable fields, wizards, many fields) get sent
to the model — and even then only the structured `FormSpec`, never raw DOM.

The data produced is intentionally fake-but-valid: it must pass client-side
validation so the form actually submits and reveals its backend endpoint, while
never carrying a real identity or secret.
"""

from __future__ import annotations

import ast
import operator
import re

from ..store.models import FormSpec
from . import gating
from .client import LLMClient

# Heuristic values keyed by the input's `type` attribute. These are the cheap,
# deterministic answers that cover the overwhelming majority of fields.
_TYPE_DEFAULTS: dict[str, str] = {
    "email": "test@example.com",
    "password": "Passw0rd!23",
    "search": "test",
    "number": "1",
    "tel": "0900000000",
    "url": "https://example.com",
    "date": "2024-01-01",
    "text": "test",
}

# Substring hints in a field's name/id/placeholder -> value, used when the bare
# `type` is generic (e.g. type=text but the field is clearly an email box).
_NAME_HINTS: tuple[tuple[str, str], ...] = (
    ("email", "test@example.com"),
    ("mail", "test@example.com"),
    ("phone", "0900000000"),
    ("tel", "0900000000"),
    ("mobile", "0900000000"),
    ("url", "https://example.com"),
    ("website", "https://example.com"),
    ("date", "2024-01-01"),
    ("password", "Passw0rd!23"),
    ("passwd", "Passw0rd!23"),
    ("search", "test"),
    ("query", "test"),
    ("zip", "10000"),
    ("postal", "10000"),
    ("age", "30"),
    ("user", "testuser"),
    ("name", "Test User"),
    ("comment", "test feedback"),
    ("message", "test message"),
    ("ask", "test"),
)

_NON_FILL_TYPES = {"hidden", "submit", "button", "reset", "image", "file"}


def _field_name(field: dict) -> str:
    """The usable identifier for a field — prefer payload names, then selector."""
    return (
        field.get("name")
        or field.get("id")
        or field.get("selector")
        or field.get("placeholder")
        or field.get("label")
        or ""
    )


def _is_fillable_field(field: dict) -> bool:
    """True for controls we can fill without special external state."""
    if bool(field.get("disabled")):
        return False
    ftype = (field.get("type") or "").lower()
    return ftype not in _NON_FILL_TYPES


def _heuristic_value(field: dict) -> str:
    """Best-effort deterministic value for a single field (zero tokens)."""
    tag = (field.get("tag") or "").lower()
    ftype = (field.get("type") or "").lower()
    role = (field.get("role") or "").lower()
    primary_haystack = " ".join(
        str(field.get(k, ""))
        for k in ("name", "id", "placeholder", "label")
    ).lower()
    context_haystack = " ".join(
        str(field.get(k, ""))
        for k in ("name", "id", "placeholder", "label", "context")
    ).lower()

    # <select> / radio-like: pick the first declared option if any.
    options = field.get("options")
    if tag == "select" or tag == "mat-select" or role == "combobox" or options:
        if options:
            first = options[0]
            # options may be plain strings or {value/label} dicts.
            if isinstance(first, dict):
                return str(first.get("value") or first.get("label") or "")
            return str(first)
        return ""

    # checkbox toggles to "on" (the HTML default submitted value).
    if ftype == "checkbox":
        return "on"

    captcha_answer = _simple_math_captcha_answer(context_haystack)
    if captcha_answer is not None:
        return captcha_answer

    # Sniff the semantic metadata before generic type defaults. Many SPA
    # controls expose an email field as type=text but id/label it "email".
    for needle, value in _NAME_HINTS:
        if needle in primary_haystack:
            return value

    if ftype in _TYPE_DEFAULTS:
        return _TYPE_DEFAULTS[ftype]

    # textarea / unknown text input -> generic filler.
    if tag == "textarea":
        return "test"
    return "test"


async def fill_form(form: FormSpec, client: LLMClient, threshold: int) -> dict[str, str]:
    """Produce a {field_name: value} mapping for every named field of `form`.

    Heuristic pass first (deterministic, free); if the gating layer says the
    form needs the agent AND the client is usable, ask the model to fill the
    complex fields and merge its answers over the heuristics. Sets
    `form.filled_by` to "none" / "heuristic" / "llm" accordingly.
    """
    # Make sure side_effect is classified before gating consults it. The store
    # leaves it as the model default "unknown"; gating expects it resolved.
    form.side_effect = gating.classify_side_effect(form)

    # ---- heuristic pass (every named field) ---------------------------------
    values: dict[str, str] = {}
    for field in form.fields:
        if not _is_fillable_field(field):
            continue
        name = _field_name(field)
        if not name:
            continue
        values[name] = _heuristic_value(field)

    if not values:
        # Nothing fillable (e.g. a form of only buttons) — record honestly.
        form.filled_by = "none"
        return values

    form.filled_by = "heuristic"

    # ---- agent pass (only when warranted and possible) ----------------------
    mode = getattr(client.llm_config, "form_fill_mode", "auto")
    should_use_llm = mode == "always" or gating.needs_agent_for_form(form, threshold)
    if client.enabled and should_use_llm:
        llm_values = await _llm_fill(form, client)
        if llm_values:
            # Model answers override heuristics for the fields it addressed.
            for name, value in llm_values.items():
                if name in values:
                    values[name] = str(value)
            form.filled_by = "llm"

    return values


async def _llm_fill(form: FormSpec, client: LLMClient) -> dict[str, str] | None:
    """Ask the model for values for the form's fields (structured output)."""
    # Compact, structured description of the form — never raw DOM (plan §0.4).
    field_lines = []
    for field in form.fields:
        if not _is_fillable_field(field):
            continue
        name = _field_name(field)
        if not name:
            continue
        descriptor = {
            "name": name,
            "type": field.get("type") or field.get("tag") or "text",
            "placeholder": field.get("placeholder") or "",
            "label": field.get("label") or "",
            "context": field.get("context") or "",
            "required": bool(field.get("required")),
        }
        opts = field.get("options")
        if opts:
            descriptor["options"] = opts
        field_lines.append(descriptor)

    system = (
        "You generate fake-but-valid test data to submit a web form during an "
        "authorized recon scan. Values must pass typical client-side validation "
        "(correct format) but must NOT be real identities, secrets, or payment "
        "details. For <select>/options fields, choose one of the offered options."
    )
    user = (
        "Return a value for every field below. Form action="
        f"{form.action!r} method={form.method!r}.\n"
        f"Fields: {field_lines}"
    )
    # Schema mirrors the field set: an object of name -> string value.
    schema = {
        "type": "object",
        "properties": {
            "values": {
                "type": "object",
                "description": "Mapping of field name to its filled value.",
                "additionalProperties": {"type": "string"},
            }
        },
        "required": ["values"],
    }

    result = await client.complete_json(system, user, schema, label="form_fill")
    if not result:
        return None
    raw = result.get("values")
    if not isinstance(raw, dict):
        return None
    # Coerce to {str: str}; ignore anything the model invented that isn't a field.
    return {str(k): str(v) for k, v in raw.items()}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _simple_math_captcha_answer(text: str) -> str | None:
    """Solve simple text math CAPTCHAs; do not guess image/opaque CAPTCHAs."""
    lowered = (text or "").lower()
    if "captcha" not in lowered and "what is" not in lowered:
        return None
    what_idx = lowered.find("what is")
    captcha_idx = lowered.find("captcha")
    if what_idx >= 0:
        tail = lowered[what_idx:]
    elif captcha_idx >= 0:
        tail = lowered[captcha_idx:]
    else:
        tail = lowered
    normalized = tail.replace("x", "*").replace("\u00d7", "*")
    for match in re.finditer(r"(\d[\d\s+\-*/().%]{1,40}\d)", normalized):
        expr = re.sub(r"\s+", "", match.group(1))
        if not re.fullmatch(r"[\d+\-*/().%]+", expr):
            continue
        if not any(op in expr for op in "+-*/%"):
            continue
        try:
            value = _eval_math_expr(expr)
        except Exception:
            continue
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value)
    return None


def _eval_math_expr(expr: str):
    node = ast.parse(expr, mode="eval").body
    return _eval_math_node(node)


def _eval_math_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_math_node(node.left), _eval_math_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_math_node(node.operand))
    raise ValueError("unsupported expression")
