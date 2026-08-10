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
    "datetime-local": "2024-01-01T12:00",
    "month": "2024-01",
    "week": "2024-W01",
    "time": "12:00",
    "color": "#336699",
    "range": "1",
    "contenteditable": "test",
    "textbox": "test",
    "text": "test",
}

_AUTOCOMPLETE_DEFAULTS: dict[str, str] = {
    "email": "test@example.com",
    "username": "testuser",
    "name": "Test User",
    "given-name": "Test",
    "family-name": "User",
    "tel": "0900000000",
    "url": "https://example.com",
    "postal-code": "10000",
    "current-password": "Passw0rd!23",
    "new-password": "Passw0rd!23",
    "one-time-code": "123456",
    "organization": "Example Research",
    "street-address": "123 Test Street",
    "country": "VN",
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


def field_key(field: dict) -> str:
    """Stable key used between extraction, LLM output, and browser controls."""
    return field.get("name") or field.get("id") or field.get("selector") or ""


def field_is_fillable(field: dict) -> bool:
    """Whether changing this field is meaningful and browser-supported."""
    ftype = str(field.get("type") or "").lower()
    if field.get("disabled") or field.get("readonly"):
        return False
    return ftype not in {
        "hidden", "submit", "button", "reset", "image",
    }


def form_value_signature(form: FormSpec) -> tuple:
    """Hashable constraint signature for safely reusing generated test values."""
    fields = []
    for field in form.fields:
        key = field_key(field)
        if not key or not field_is_fillable(field):
            continue
        options = tuple(
            (
                str(item.get("value") or ""),
                bool(item.get("disabled")),
            )
            if isinstance(item, dict)
            else (str(item), False)
            for item in (field.get("options") or [])
        )
        fields.append(
            (
                key,
                str(field.get("tag") or ""),
                str(field.get("type") or ""),
                str(field.get("label") or ""),
                str(field.get("placeholder") or ""),
                str(field.get("autocomplete") or ""),
                bool(field.get("required")),
                *(str(field.get(name) or "") for name in (
                    "pattern", "min", "max", "step", "minlength", "maxlength", "accept"
                )),
                options,
            )
        )
    return tuple(fields)


def _bounded_text(value: str, field: dict) -> str:
    try:
        minimum = max(0, int(field.get("minlength") or 0))
    except (TypeError, ValueError):
        minimum = 0
    try:
        maximum = int(field.get("maxlength") or 0)
    except (TypeError, ValueError):
        maximum = 0
    if minimum and len(value) < minimum:
        value = (value + "x" * minimum)[:minimum]
    if maximum > 0:
        value = value[:maximum]
    return value


def _heuristic_value(field: dict) -> str:
    """Best-effort deterministic value for a single field (zero tokens)."""
    tag = (field.get("tag") or "").lower()
    ftype = (field.get("type") or "").lower()

    autocomplete = str(field.get("autocomplete") or "").lower().split()
    for token in reversed(autocomplete):
        if token in _AUTOCOMPLETE_DEFAULTS:
            return _bounded_text(_AUTOCOMPLETE_DEFAULTS[token], field)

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
                    if not (isinstance(item, dict) and item.get("disabled"))
                    and (item.get("value") if isinstance(item, dict) else item)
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

    if ftype in {"number", "range"}:
        raw = field.get("min")
        try:
            value = float(raw) if raw not in {None, ""} else 1
            maximum = field.get("max")
            if maximum not in {None, ""}:
                value = min(value, float(maximum))
            return str(int(value)) if float(value).is_integer() else str(value)
        except (TypeError, ValueError):
            return "1"

    # Direct type match wins first.
    if ftype in _TYPE_DEFAULTS:
        return _bounded_text(_TYPE_DEFAULTS[ftype], field)

    # Otherwise sniff the name/id/placeholder for a hint.
    haystack = " ".join(
        str(field.get(k, ""))
        for k in ("name", "id", "label", "placeholder", "autocomplete", "inputmode")
    ).lower()
    for needle, value in _NAME_HINTS:
        if needle in haystack:
            return _bounded_text(value, field)

    # textarea / unknown text input -> generic filler.
    if tag == "textarea":
        return _bounded_text("test", field)
    return _bounded_text("test", field)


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
        name = field_key(field)
        if not name or not field_is_fillable(field):
            continue
        values[name] = _heuristic_value(field)

    if not values:
        # Nothing fillable (e.g. a form of only buttons) — record honestly.
        form.filled_by = "none"
        return values

    form.filled_by = "heuristic"

    # ---- agent pass (only when warranted and possible) ----------------------
    if client.enabled and gating.needs_agent_for_form(form, threshold):
        llm_values = await _llm_fill(form, client, current_values=values)
        if llm_values:
            # Model answers override heuristics for the fields it addressed.
            for name, value in llm_values.items():
                if name in values:
                    values[name] = str(value)
            form.filled_by = "llm"

    return values


async def refine_form_values(
    form: FormSpec,
    current_values: dict[str, str],
    validation_errors: list[dict],
    client: LLMClient,
) -> dict[str, str] | None:
    """Repair browser-rejected values from structured constraint evidence."""
    if not client.enabled or not validation_errors:
        return None
    return await _llm_fill(
        form,
        client,
        current_values=current_values,
        validation_errors=validation_errors,
    )


async def _llm_fill(
    form: FormSpec,
    client: LLMClient,
    *,
    current_values: dict[str, str] | None = None,
    validation_errors: list[dict] | None = None,
) -> dict[str, str] | None:
    """Ask the model for values for the form's fields (structured output)."""
    # Compact, structured description of the form — never raw DOM (plan §0.4).
    field_lines = []
    for field in form.fields:
        name = field_key(field)
        if not name or not field_is_fillable(field):
            continue
        descriptor = {
            "key": name,
            "type": field.get("type") or field.get("tag") or "text",
            "label": field.get("label") or "",
            "placeholder": field.get("placeholder") or "",
            "autocomplete": field.get("autocomplete") or "",
            "required": bool(field.get("required")),
        }
        for constraint in (
            "pattern", "min", "max", "step", "minlength", "maxlength", "accept"
        ):
            if field.get(constraint) not in {None, ""}:
                descriptor[constraint] = field[constraint]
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
        f"Fields: {field_lines}.\n"
        f"Current values: {current_values or {}}.\n"
        f"Browser validation errors: {validation_errors or []}. "
        "When errors are present, repair them. Keep valid current values where possible."
    )
    field_keys = list(dict.fromkeys(item["key"] for item in field_lines))
    schema = {
        "type": "object",
        "properties": {
            "values": {
                "type": "object",
                "description": "Mapping of field name to its filled value.",
                "properties": {
                    key: {"type": "string"} for key in field_keys
                },
                "required": field_keys,
                "additionalProperties": False,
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
