"""UC5 — Evidence-bounded endpoint enrichment.

Takes deduped actionable endpoints and asks the model for a compact semantic
annotation. The model may infer only from discovery metadata supplied in the
prompt; observed facts remain separate on ``ApiEndpoint``.

Each endpoint is given a short integer index (its position in the batch) and the
model echoes that index, NOT the full key. Echoing long URL keys verbatim was a
real bug: 30+ keys overflowed the output-token ceiling (stop_reason=max_tokens)
before a single classification completed, yielding an empty result. A 1-2 digit
index is cheap to echo and we map it back to the exact endpoint locally.
"""

from __future__ import annotations

from ..store.models import ApiEndpoint
from .client import LLMClient

_BATCH_SIZE = 25

_CATEGORIES = (
    "auth",
    "identity",
    "data",
    "content",
    "search",
    "file",
    "messaging",
    "billing",
    "admin",
    "analytics",
    "configuration",
    "integration",
    "ai",
    "telemetry",
    "other",
)
_SENSITIVITY = ("public", "low", "medium", "high", "unknown")
_AUTH = ("required", "optional", "not_required", "unknown")


def _compact(ep: ApiEndpoint) -> str:
    """One-line evidence record; never includes response bodies or secrets."""
    params = ",".join(ep.param_names)
    statuses = ",".join(str(value) for value in sorted(ep.status_codes))
    sources = ",".join(sorted(ep.sources or {ep.source}))
    operations = ",".join(sorted(ep.operation_names))
    content_types = ",".join(sorted(ep.content_types))
    return (
        f"{ep.method.upper()} {ep.url_template} params=[{params}] "
        f"status=[{statuses}] source=[{sources}] resource={ep.resource_type} "
        f"content_type=[{content_types}] operations=[{operations}]"
    )


def _batches(items: list[ApiEndpoint], size: int) -> list[list[ApiEndpoint]]:
    """Split a list into consecutive chunks of at most `size`."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "endpoints": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {"type": "integer"},
                        "category": {"type": "string", "enum": list(_CATEGORIES)},
                        "summary": {"type": "string"},
                        "sensitivity": {
                            "type": "string",
                            "enum": list(_SENSITIVITY),
                        },
                        "auth_likelihood": {
                            "type": "string",
                            "enum": list(_AUTH),
                        },
                        "confidence": {"type": "number"},
                        "evidence_basis": {"type": "string"},
                    },
                    "required": [
                        "i",
                        "category",
                        "summary",
                        "sensitivity",
                        "auth_likelihood",
                        "confidence",
                        "evidence_basis",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["endpoints"],
        "additionalProperties": False,
    }


def _normalise(entry: dict) -> dict | None:
    category = str(entry.get("category") or "").strip().lower()
    sensitivity = str(entry.get("sensitivity") or "").strip().lower()
    auth = str(entry.get("auth_likelihood") or "").strip().lower()
    if category not in _CATEGORIES or sensitivity not in _SENSITIVITY or auth not in _AUTH:
        return None
    try:
        confidence = max(0.0, min(1.0, float(entry.get("confidence"))))
    except (TypeError, ValueError):
        return None
    summary = " ".join(str(entry.get("summary") or "").split())[:180]
    evidence = " ".join(str(entry.get("evidence_basis") or "").split())[:220]
    if not summary or not evidence:
        return None
    return {
        "category": category,
        "summary": summary,
        "sensitivity": sensitivity,
        "auth_likelihood": auth,
        "confidence": round(confidence, 3),
        "evidence_basis": evidence,
    }


async def enrich_endpoints(
    endpoints: list[ApiEndpoint], client: LLMClient
) -> dict[str, dict]:
    """Return ``{endpoint.key(): structured annotation}``.

    Each batch gets one primary call. If the model omits entries, a single
    repair call contains only the missing records. Invalid indices/enums are
    ignored locally rather than attached to the wrong endpoint.
    """
    if not client.enabled or not endpoints:
        return {}

    system = (
        "You enrich HTTP API endpoints found during an authorized application "
        "inventory. Use ONLY the method, URL template, parameter names, status "
        "codes, source, resource type, content type, and operation names supplied. Do not "
        "invent behavior, data, authentication, or vulnerabilities. When the "
        "evidence is ambiguous, use unknown and lower confidence. `summary` must "
        "describe likely purpose, not claim an observed fact. `evidence_basis` "
        "must name the specific supplied clues supporting the inference. Return "
        "exactly one item for every integer index."
    )
    schema = _schema()
    result: dict[str, dict] = {}

    for batch in _batches(endpoints, _BATCH_SIZE):
        # Present a short index per endpoint; the model echoes the index (cheap)
        # rather than the long URL key. We map index -> key locally.
        index_to_key = {i: ep.key() for i, ep in enumerate(batch)}
        records = {i: _compact(ep) for i, ep in enumerate(batch)}
        user = "Enrich every endpoint below; echo each index `i`.\n" + "\n".join(
            f"{i}: {record}" for i, record in records.items()
        )
        response = await client.complete_json(system, user, schema, label="endpoint_enrich")
        if not response:
            break

        accepted: set[int] = set()

        def consume(
            payload: dict,
            keys: dict[int, str],
            accepted_indices: set[int],
        ) -> None:
            for entry in payload.get("endpoints") or []:
                if not isinstance(entry, dict):
                    continue
                try:
                    idx = int(entry.get("i"))
                    key = keys[idx]
                except (ValueError, KeyError, TypeError):
                    continue
                normalised = _normalise(entry)
                if normalised is None:
                    continue
                result[key] = normalised
                accepted_indices.add(idx)

        consume(response, index_to_key, accepted)
        missing = [i for i in records if i not in accepted]
        if missing and not client.budget_exceeded():
            repair_user = (
                "The prior answer omitted or invalidated these records. Return "
                "exactly these indices and no others.\n"
                + "\n".join(f"{i}: {records[i]}" for i in missing)
            )
            repaired = await client.complete_json(
                system, repair_user, schema, label="endpoint_enrich_repair"
            )
            if repaired:
                consume(repaired, index_to_key, accepted)

    return result


async def classify_endpoints(
    endpoints: list[ApiEndpoint], client: LLMClient
) -> dict[str, str]:
    """Backward-compatible category-only projection."""
    enriched = await enrich_endpoints(endpoints, client)
    return {key: value["category"] for key, value in enriched.items()}
