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

from urllib.parse import urlsplit

from .models import (
    SIDE_EFFECT_IDEMPOTENT,
    SIDE_EFFECT_MUTATING,
    SIDE_EFFECT_UNKNOWN,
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
# Sources where we actually observed the request on the wire (so the HTTP method
# is fact, not a guess). Anything else (a route fragment scraped from a JS
# bundle) has an *inferred* method — its default GET tells us nothing.
_OBSERVED_SOURCES = {"network", "dom_attr"}

# Path/verb tokens that name a state-changing action. Used ONLY to upgrade an
# endpoint whose method was inferred (not observed): a js_bundle route called
# ".../delete" or ".../handle-action" is almost certainly a mutation even though
# it was scraped with a default GET. Observed GETs are never upgraded.
_MUTATING_VERB_HINTS = (
    "/delete", "/remove", "/create", "/update", "/add", "/edit", "/save",
    "/store", "/approve", "/reject", "/assign", "/handle-action", "/import",
    "/upload", "/destroy", "/disable", "/enable", "/revoke", "/duplicate",
    "delete", "create", "update", "remove", "handle-action",
)

# File-upload signals for forms whose real <input type=file> is hidden behind a
# widget (Moodle's filepicker renders type=hidden named "userfile"/"importfile"
# plus a "*filechoose" button — there is no input[type=file] in the DOM).
_FILE_NAME_MARKERS = (
    "userfile", "importfile", "attachment", "filepicker", "filemanager",
    "repository", "draftfile",
)
_FILECHOOSE_MARKERS = ("filechoose", "choose-file", "choosefile")

# Server-path markers: a path with a file extension (.php/.json/...) or under a
# known backend prefix is a real endpoint. Anything else scraped from a JS bundle
# is most likely a client-router fragment (apiBase + "/delete") rather than a
# directly-reachable server endpoint — see _is_route_fragment.
_SERVER_PATH_PREFIXES = (
    "/api/", "/lib/", "/admin/", "/local/", "/blocks/", "/mod/", "/theme/",
    "/course/", "/grade/", "/grades/", "/question/", "/user/", "/badges/",
    "/message/", "/contentbank/", "/reportbuilder/", "/pluginfile",
    "/draftfile", "/webservice", "/calendar/", "/login/", "/my/",
)
_FILE_EXT_HINT = "."  # a dot in the LAST path segment => looks like a real file

# Public surface that stays reachable WITHOUT a session, so it must not be
# flagged auth_required even on an authenticated run: the login/registration
# flow itself, and the unauthenticated metadata/probe paths.
_PUBLIC_PATH_HINTS = (
    "/login",
    "/signin",
    "/sign-in",
    "/logout",
    "/register",
    "/signup",
    "/sign-up",
    "/forgot",
    "/reset-password",
    "/password/reset",
    "/robots.txt",
    "/sitemap.xml",
    "/swagger",
    "/openapi",
    "/.well-known",
    "/graphql",
)


def _looks_public(ep: ApiEndpoint) -> bool:
    """True when an endpoint is part of the unauthenticated surface.

    Used only to *exclude* clearly-public endpoints from the authenticated-run
    auth_required heuristic — static assets, the login/registration flow, and the
    metadata probe paths. Everything else discovered on an authenticated crawl is
    assumed to sit behind the session.
    """
    if ep.category == "static":
        return True
    path = ep.url_template.split("?", 1)[0].split("#", 1)[0].lower()
    return any(hint in path for hint in _PUBLIC_PATH_HINTS)


def equiv_class(ep: ApiEndpoint, *, auth_required: bool | None = None) -> str:
    """Group key: one representative per handler, host- and query-insensitive.

    Form: ``"<auth>:<METHOD> <path-template>"`` where ``<auth>`` is ``a`` (gated)
    or ``p`` (public). The scheme+host are dropped (so http/https and host
    aliases of the same handler collapse) and the query/fragment are stripped
    (so ``/search?q=`` and ``/search?q=&sort=`` collapse). The path template —
    with its ``{id}``/``{slug}`` placeholders already in place — identifies the
    handler, exactly what the checklist wants one representative of (KE_HOACH §B,
    "gom đại diện cho 4.7"). auth_class keeps a public and an authenticated view
    of the same path in separate classes, since they are different test targets.

    `auth_required` overrides ep.auth_required when given (so this can run before
    the field is assigned within enrich_endpoint).
    """
    path = urlsplit(ep.url_template).path.rstrip("/") or "/"
    gated = ep.auth_required if auth_required is None else auth_required
    auth = "a" if gated else "p"
    return f"{auth}:{ep.method.upper()} {path}"


def _is_route_fragment(ep: ApiEndpoint) -> bool:
    """True for a JS-scraped path that is a client-router fragment, not a
    confirmed server endpoint.

    The crawler pulls strings like ``apiBase + "/delete"`` out of JS bundles and
    records them as ``/delete`` — a relative route the SPA joins to some base at
    runtime, not a directly-reachable URL. We treat a path as a fragment when ALL
    hold: it came from a js_bundle (never observed on the wire), we never saw a
    real HTTP status for it, it has no file extension in its last segment, and it
    is not under a known backend prefix. The handoff carries this so the WSTG
    phase verifies existence (a benign HEAD/GET) before firing anything — vital
    when the agent has full rights and a phantom ``/delete`` could be a live one.
    """
    if ep.source in _OBSERVED_SOURCES or ep.status_codes:
        return False
    path = urlsplit(ep.url_template).path
    low = path.lower()
    if any(low.startswith(pfx) or pfx.rstrip("/") == low for pfx in _SERVER_PATH_PREFIXES):
        return False
    last = path.rsplit("/", 1)[-1]
    return _FILE_EXT_HINT not in last  # has an extension => looks like a real file


def _infer_mutating(ep: ApiEndpoint, method: str) -> bool:
    """Decide side_effect when the HTTP method is real OR only inferred.

    A mutating HTTP verb is always mutating. For an endpoint whose method was
    NOT observed on the wire (scraped from a JS bundle, defaulting to GET), fall
    back to the path: a route named ``.../delete`` / ``.../handle-action`` is a
    mutation regardless of the placeholder GET. An *observed* GET is trusted and
    never upgraded — we saw it behave as a read.
    """
    if method in _MUTATING_METHODS:
        return True
    if ep.source in _OBSERVED_SOURCES:
        return False  # trust an observed GET/HEAD
    path = urlsplit(ep.url_template).path.lower()
    return any(hint in path for hint in _MUTATING_VERB_HINTS)


def enrich_endpoint(ep: ApiEndpoint, *, authenticated: bool = False) -> ApiEndpoint:
    """Fill the handoff facets on one endpoint in place; return it.

    `authenticated` is True when the run held a valid session during the crawl.
    In that case an endpoint that ISN'T part of the public surface is treated as
    auth_required even without a 401/403 — because logged in, the app answers 200
    where it would have answered 401/403 anonymously. Without this the whole
    authenticated surface looks public and IDOR/authz checks get zero candidates.
    """
    method = ep.method.upper()
    saw_auth_status = bool(ep.status_codes & _AUTH_STATUSES)
    ep.auth_required = saw_auth_status or (authenticated and not _looks_public(ep))
    # method_confidence records WHETHER the verb is fact or a guess, so the
    # downstream tester knows when to verify before firing a destructive call.
    ep.method_confidence = "observed" if ep.source in _OBSERVED_SOURCES else "inferred"
    ep.side_effect = (
        SIDE_EFFECT_MUTATING if _infer_mutating(ep, method) else SIDE_EFFECT_IDEMPOTENT
    )
    types = tuple(tok.strip("{}") for tok in _PARAM_TOKENS if tok in ep.url_template)
    ep.has_path_params = bool(types)
    ep.path_param_types = types
    ep.accepts_body = ep.side_effect == SIDE_EFFECT_MUTATING or (
        method != "GET" and bool(ep.param_names)
    )
    # A multipart body is the network-level signal of a file upload endpoint
    # (the form-level signal lives on FormSpec.accepts_file).
    ep.accepts_file = ep.body_content_type == "multipart"
    ep.route_fragment = _is_route_fragment(ep)
    ep.equiv_class = equiv_class(ep)
    ep.confidence = _SOURCE_CONFIDENCE.get(ep.source, 0.3)
    return ep


def _field_accepts_file(field: dict) -> bool:
    """True if a form field is (or fronts) a file upload control.

    Covers the native ``<input type=file>`` case AND widget-based pickers where
    the real input is a hidden field plus a chooser button — notably Moodle's
    filepicker (``<input type=hidden name=userfile>`` + a ``*filechoose``
    button), which has no ``input[type=file]`` in the DOM at all.
    """
    if str(field.get("type", "")).lower() == "file":
        return True
    name = str(field.get("name", "")).lower()
    fid = str(field.get("id", "")).lower()
    sel = str(field.get("selector", "")).lower()
    if name.endswith("file") or fid.endswith("file"):
        return True
    hay = f"{name} {fid} {sel}"
    if any(m in hay for m in _FILE_NAME_MARKERS):
        return True
    return any(m in fid or m in sel for m in _FILECHOOSE_MARKERS)


def _form_looks_public(form: FormSpec) -> bool:
    """True when a form's action is part of the unauthenticated surface.

    Mirrors `_looks_public` for endpoints: the login/registration flow and the
    metadata/probe paths stay reachable without a session. A virtual SPA form
    with no action is treated as gated on an authenticated run (it lives on a
    page we only reached while logged in).
    """
    if form.category == "auth":
        return True
    action = (form.action or "").split("?", 1)[0].split("#", 1)[0].lower()
    if not action:
        return False
    return any(hint in action for hint in _PUBLIC_PATH_HINTS)


def enrich_form(form: FormSpec, *, authenticated: bool = False) -> FormSpec:
    """Fill handoff facets on one form in place; return it.

    `authenticated` reflects whether the crawl held a valid session, so a form
    whose action isn't public is flagged auth_required — the same inference
    enrich_endpoint makes, giving form-scoped authz checks real candidates.
    """
    form.accepts_file = any(_field_accepts_file(f) for f in form.fields)
    # A form is an endpoint addressed by its action URL — give it the same
    # neutral category so form-scoped WSTG rules (e.g. password-policy on auth
    # forms) can filter on it. Local import avoids an import cycle at module load.
    if form.category is None and form.action:
        from ..agent.classifier import category_for_url

        form.category = category_for_url(form.action)
    # Resolve side_effect deterministically from method + sensitive fields so
    # every exported form carries a real class — forms never submitted during the
    # crawl would otherwise keep the DOM extractor's "unknown" default, blinding
    # mutating-form WSTG rules. classify_side_effect never returns "unknown".
    if form.side_effect == SIDE_EFFECT_UNKNOWN:
        from ..agent.gating import classify_side_effect

        form.side_effect = classify_side_effect(form)
    form.auth_required = authenticated and not _form_looks_public(form)
    return form


def enrich_store(store, *, authenticated: bool = False) -> None:
    """Enrich every endpoint + form held by an EndpointStore (in place).

    `authenticated` reflects whether the crawl ran with a valid session, so
    enrich_endpoint can infer auth_required for the logged-in surface.
    """
    for ep in store.api_endpoints:
        enrich_endpoint(ep, authenticated=authenticated)
        # sibling_count needs the store's cardinality tracker (post-crawl it is
        # complete), so it's filled here rather than in the pure enrich_endpoint.
        # It counts distinct concrete values seen at THIS template's parameter
        # positions ({id}/{slug}/...), so a fixed path with no params is 0 and a
        # busy listing reads as "applies to N variants".
        example = ep.raw_examples[0] if ep.raw_examples else ep.url_template
        try:
            ep.sibling_count = store.variant_count(ep.url_template, example)
        except Exception:
            ep.sibling_count = 0
    for form in store.forms:
        enrich_form(form, authenticated=authenticated)
