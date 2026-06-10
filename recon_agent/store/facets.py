"""Deterministic facet enrichment (plan KE_HOACH §B.3) — 0 token.

Turns the raw recon collections into a *queryable* shape by tagging each endpoint
and form with OWASP-neutral attributes (auth_required, side_effect, path params,
accepts_body/file, equiv_class). The OWASP-checklist phase then pulls candidates
per WSTG item by filtering on these — it never re-scans the whole endpoint list.

Everything here is a pure function of data we already collected, so it runs
regardless of whether the LLM is enabled. This is what fixes the "category=null /
no facets" gap that made later phases re-read everything.
"""

from __future__ import annotations

from .models import (
    SIDE_EFFECT_IDEMPOTENT,
    SIDE_EFFECT_MUTATING,
    ApiEndpoint,
    FormSpec,
)

# Path-template placeholders emitted by normalize.template_path.
_PARAM_TOKENS = ("{id}", "{uuid}", "{slug}", "{hash}", "{date}")
_MUTATING_METHODS = {"POST", "PUT", "DELETE", "PATCH"}
# Statuses that mean "this resource is gated behind authn/authz".
_AUTH_STATUSES = {401, 403}
# Source strength → confidence (network traffic is the strongest evidence).
_SOURCE_CONFIDENCE = {"network": 1.0, "dom_attr": 0.6, "js_bundle": 0.3}


def equiv_class(ep: ApiEndpoint) -> str:
    """Group key: same method + path template, ignoring query-param variations.

    `/search?q=` and `/search?q=&sort=` collapse to one class, so the checklist
    can test a single representative and note it covers the siblings. The query
    (and any fragment) is stripped — the path template identifies the handler.
    """
    base = ep.url_template.split("?", 1)[0].split("#", 1)[0]
    return f"{ep.method.upper()} {base}"


def enrich_endpoint(ep: ApiEndpoint) -> ApiEndpoint:
    """Fill the handoff facets on one endpoint in place; return it."""
    method = ep.method.upper()
    ep.auth_required = bool(ep.status_codes & _AUTH_STATUSES)
    ep.side_effect = (
        SIDE_EFFECT_MUTATING if method in _MUTATING_METHODS else SIDE_EFFECT_IDEMPOTENT
    )
    types = tuple(tok.strip("{}") for tok in _PARAM_TOKENS if tok in ep.url_template)
    ep.has_path_params = bool(types)
    ep.path_param_types = types
    ep.accepts_body = method in _MUTATING_METHODS or (
        method != "GET" and bool(ep.param_names)
    )
    # A multipart body is the network-level signal of a file upload endpoint
    # (the form-level signal lives on FormSpec.accepts_file).
    ep.accepts_file = ep.body_content_type == "multipart"
    ep.equiv_class = equiv_class(ep)
    ep.confidence = _SOURCE_CONFIDENCE.get(ep.source, 0.3)
    return ep


def enrich_form(form: FormSpec) -> FormSpec:
    """Fill handoff facets on one form in place; return it."""
    form.accepts_file = any(
        str(f.get("type", "")).lower() == "file" for f in form.fields
    )
    return form


def enrich_store(store) -> None:
    """Enrich every endpoint + form held by an EndpointStore (in place)."""
    for ep in store.api_endpoints:
        enrich_endpoint(ep)
        # sibling_count needs the store's cardinality tracker (post-crawl it is
        # complete), so it's filled here rather than in the pure enrich_endpoint.
        example = ep.raw_examples[0] if ep.raw_examples else ep.url_template
        try:
            ep.sibling_count = store.max_sibling_count(example)
        except Exception:
            ep.sibling_count = 0
    for form in store.forms:
        enrich_form(form)
