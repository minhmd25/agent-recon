"""UC5 — Endpoint classifier.

Takes the deduped `ApiEndpoint` list and asks the model to assign a coarse
category to each (auth / crud / admin / search / upload / payment / static / ...)
so the report can be grouped meaningfully. Endpoints are compacted to a single
line each — `METHOD path params=[...]` — and sent in batches so a large surface
costs only a handful of calls (plan §6.6 UC5).

Each endpoint is given a short integer index (its position in the batch) and the
model echoes that index, NOT the full key. Echoing long URL keys verbatim was a
real bug: 30+ keys overflowed the output-token ceiling (stop_reason=max_tokens)
before a single classification completed, yielding an empty result. A 1-2 digit
index is cheap to echo and we map it back to the exact endpoint locally.
"""

from __future__ import annotations

from ..store.models import ApiEndpoint
from .client import LLMClient

# Largest number of endpoints to describe in one structured call. Kept modest so
# the echoed indices + categories comfortably fit the output-token ceiling.
_BATCH_SIZE = 40


def _compact(ep: ApiEndpoint) -> str:
    """One-line, token-cheap description of an endpoint for the prompt."""
    params = ",".join(ep.param_names)
    return f"{ep.method.upper()} {ep.url_template} params=[{params}]"


def _batches(items: list[ApiEndpoint], size: int) -> list[list[ApiEndpoint]]:
    """Split a list into consecutive chunks of at most `size`."""
    return [items[i : i + size] for i in range(0, len(items), size)]


async def classify_endpoints(
    endpoints: list[ApiEndpoint], client: LLMClient
) -> dict[str, str]:
    """Return `{endpoint.key(): category}` for the given endpoints.

    Batches up to 50 endpoints per LLM call. Returns `{}` when the client is
    disabled. If the budget is exhausted partway through, whatever has been
    classified so far is returned (the client yields None once over budget).
    """
    if not client.enabled or not endpoints:
        return {}

    system = (
        "You classify HTTP API endpoints discovered during an authorized recon "
        "scan. For each endpoint assign one concise lowercase `category` such as "
        "auth, user, crud, admin, search, upload, payment, config, static, or "
        "other. Echo back the integer `i` you were given for each endpoint so "
        "answers can be matched. Classify every endpoint in the batch."
    )

    schema = {
        "type": "object",
        "properties": {
            "classes": {
                "type": "array",
                "description": "One classification per endpoint.",
                "items": {
                    "type": "object",
                    "properties": {
                        "i": {
                            "type": "integer",
                            "description": "The endpoint index, echoed verbatim.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Coarse category for the endpoint.",
                        },
                    },
                    "required": ["i", "category"],
                },
            }
        },
        "required": ["classes"],
    }

    result: dict[str, str] = {}

    for batch in _batches(endpoints, _BATCH_SIZE):
        # Present a short index per endpoint; the model echoes the index (cheap)
        # rather than the long URL key. We map index -> key locally.
        index_to_key = {i: ep.key() for i, ep in enumerate(batch)}
        lines = [f"{i}: {_compact(ep)}" for i, ep in enumerate(batch)]
        user = (
            "Classify each endpoint below. Return one entry per endpoint, echoing "
            "its index `i`.\n" + "\n".join(lines)
        )

        response = await client.complete_json(
            system, user, schema, label="endpoint_classify"
        )
        if not response:
            # Disabled / over budget / error: stop, keep what we have.
            break

        for entry in response.get("classes") or []:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("i")
            category = entry.get("category")
            if idx is None or not category:
                continue
            try:
                key = index_to_key[int(idx)]
            except (ValueError, KeyError, TypeError):
                continue
            result[key] = str(category)

    return result
