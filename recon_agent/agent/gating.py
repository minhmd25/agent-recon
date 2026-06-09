"""Gating — the explicit heuristic that decides whether the LLM is needed.

Plan §4 + §6.5: the LLM is a *guest*, not the engine. Anything code can do, code
does. Every LLM call must pass through `needs_agent_for_form()` first, so the
crawler stays deterministic and cheap by default and only spends tokens on forms
the heuristics genuinely can't fill on their own.

`classify_side_effect()` is the cheap, structural call the engine makes to decide
*submit behavior* (idempotent search/filter forms are safe to submit; mutating
ones are gated under --safe-mode). It never returns "unknown" — that value is the
dataclass default set by the DOM extractor; gating resolves it to a real class.
"""

from __future__ import annotations

from ..store.models import (
    SIDE_EFFECT_IDEMPOTENT,
    SIDE_EFFECT_MUTATING,
    FormSpec,
)

# Field names/types that mean "this form mutates state or handles secrets" — a
# GET form carrying any of these is still treated as mutating (login, signup,
# file upload, contact). Substring match against the lowercased field name/type.
_SENSITIVE_TYPES = {"password", "file", "email"}
_SENSITIVE_NAME_HINTS = ("password", "passwd", "pwd", "email", "e-mail", "file", "upload")
_NON_USER_TYPES = {"hidden", "submit", "button", "reset", "image"}

# Input types we can fill with a deterministic heuristic value (no LLM needed).
# Mirrors the value table in form_filler.py (CONTRACTS agent/form_filler.py).
_SIMPLE_TYPES = {"text", "search", "number"}

# Field names that smell like a multi-step / wizard flow — these usually need the
# agent to reason about *which* step we're on rather than a flat value map.
_WIZARD_HINTS = ("step", "wizard", "page", "next", "stage", "part")


def _field_type(field: dict) -> str:
    """Best-effort input type for a field dict (defaults to 'text')."""
    return (field.get("type") or "text").strip().lower()


def _field_name(field: dict) -> str:
    """Lowercased field name (may be empty for unnamed inputs)."""
    return (
        field.get("name")
        or field.get("id")
        or field.get("selector")
        or field.get("placeholder")
        or field.get("label")
        or ""
    ).strip().lower()


def _is_user_field(field: dict) -> bool:
    """True for fields a crawler can reasonably fill like a user."""
    if bool(field.get("disabled")):
        return False
    return _field_type(field) not in _NON_USER_TYPES


def _is_sensitive(field: dict) -> bool:
    """True if a field handles credentials/files/email (forces 'mutating')."""
    ftype = _field_type(field)
    if ftype in _SENSITIVE_TYPES:
        return True
    name = _field_name(field)
    return any(hint in name for hint in _SENSITIVE_NAME_HINTS)


def classify_side_effect(form: FormSpec) -> str:
    """Decide whether submitting this form has a side effect (plan §5.3).

    - "idempotent": method GET and no password/file/email field — search/filter
      forms whose result is just a (re)read; safe to submit even in safe mode.
    - "mutating": everything else (any non-GET method, or a GET form that still
      touches credentials/files/email).

    Never returns "unknown": that is the model default the DOM extractor leaves
    in place; this resolves it to a concrete class.
    """
    method = (form.method or "").strip().lower()
    fields = [f for f in form.fields if _is_user_field(f)]
    if method == "get" and not any(_is_sensitive(f) for f in fields):
        return SIDE_EFFECT_IDEMPOTENT
    return SIDE_EFFECT_MUTATING


def _is_simple_fillable(field: dict) -> bool:
    """True if code can guess this field's value from its name/type alone.

    A simple field is a text/search/number input *with a usable name* — we need
    the name to key the value into the submitted payload. Anything else (a
    select with no obvious default, an unnamed input, a checkbox/radio group,
    an exotic type) is left to the agent.
    """
    if not _field_name(field):
        return False
    return _field_type(field) in _SIMPLE_TYPES


def _is_guessable(field: dict) -> bool:
    """True if the heuristic value table can produce a value for this field.

    This is broader than `_is_simple_fillable`: the heuristic in form_filler.py
    also handles email/password/tel/url/date inputs and selects (first option).
    A field is *un*guessable when it has no usable name, OR it is a free-form
    type the heuristic has no recipe for (textarea, contenteditable, an unknown
    custom type) — those are exactly the cases worth spending a token on.
    """
    if not _field_name(field):
        return False
    ftype = _field_type(field)
    # Types the deterministic heuristic knows how to fill (see form_filler.py).
    known = _SIMPLE_TYPES | {
        "email",
        "password",
        "tel",
        "url",
        "date",
        "hidden",
        "checkbox",
        "radio",
    }
    if ftype in known:
        return True
    # A <select> with options is guessable (pick the first option).
    if field.get("tag", "").strip().lower() == "select" and field.get("options"):
        return True
    return False


def needs_agent_for_form(form: FormSpec, threshold: int) -> bool:
    """Decide whether a form is hard enough to warrant an LLM call (plan §6.5).

    Returns False (use heuristics only) when:
      - the form is idempotent (search/filter — fixed, deterministic data), or
      - it has <= 2 fields and all of them are simple (text/search/number with
        a usable name).

    Returns True (call the agent) when:
      - any field is a file input, or a field whose value can't be guessed from
        its name/type, or
      - the form looks like a multi-step / wizard flow, or
      - it has more fields than `threshold`.
    """
    # Search/filter forms submit fixed, code-known data — never the agent.
    if classify_side_effect(form) == SIDE_EFFECT_IDEMPOTENT:
        return False

    fields = [f for f in form.fields if _is_user_field(f)]

    # Trivial forms: at most two simple, named inputs. Pure heuristic territory.
    if len(fields) <= 2 and all(_is_simple_fillable(f) for f in fields):
        return False

    # File uploads always need the agent (the heuristic has no sane file value).
    if any(_field_type(f) == "file" for f in fields):
        return True

    # Any field we can't deterministically fill -> the agent earns its keep.
    if any(not _is_guessable(f) for f in fields):
        return True

    # Multi-step / wizard hint anywhere in the field names.
    if any(any(h in _field_name(f) for h in _WIZARD_HINTS) for f in fields):
        return True

    # Big forms exceed the heuristic's comfort zone.
    return len(fields) > threshold
