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
)


def _field_name(field: dict) -> str:
    """The usable identifier for a field — prefer name, fall back to id."""
    return field.get("name") or field.get("id") or ""


def _heuristic_value(field: dict) -> str:
    """Best-effort deterministic value for a single field (zero tokens)."""
    tag = (field.get("tag") or "").lower()
    ftype = (field.get("type") or "").lower()

    # <select> / radio-like: pick the first declared option if any.
    options = field.get("options")
    if tag == "select" or options:
        if options:
            # Skip an empty placeholder when a real option exists; required
            # selects commonly use value="" for "Choose one...".
            first = next(
                (
                    item
                    for item in options
                    if (item.get("value") if isinstance(item, dict) else item)
                    not in {None, ""}
                ),
                options[0],
            )
            # options may be plain strings or {value/label} dicts.
            if isinstance(first, dict):
                return str(first.get("value") or first.get("label") or "")
            return str(first)
        return ""

    # checkbox toggles to "on" (the HTML default submitted value).
    if ftype == "checkbox":
        return "on"
    if ftype == "radio":
        return str(field.get("value") or "on")

    # Direct type match wins first.
    if ftype in _TYPE_DEFAULTS:
        return _TYPE_DEFAULTS[ftype]

    # Otherwise sniff the name/id/placeholder for a hint.
    haystack = " ".join(
        str(field.get(k, "")) for k in ("name", "id", "placeholder")
    ).lower()
    for needle, value in _NAME_HINTS:
        if needle in haystack:
            return value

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
    if client.enabled and gating.needs_agent_for_form(form, threshold):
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
        name = _field_name(field)
        if not name:
            continue
        descriptor = {
            "name": name,
            "type": field.get("type") or field.get("tag") or "text",
            "placeholder": field.get("placeholder") or "",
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
