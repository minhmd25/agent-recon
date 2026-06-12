"""Core data models — the shared vocabulary every layer speaks.

Two kinds of "endpoint" are kept strictly separate (plan §3):
  - ApiEndpoint: the real recon target (XHR/fetch/WebSocket/doc requests).
  - UiRoute:     client-side routes, used for navigation & coverage only.

These are intentionally plain dataclasses (not pydantic) so they are cheap to
create in hot loops and trivially hashable for dedup. Config/CLI input uses
pydantic (see config.py); internal collected data uses these.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ApiEndpoint:
    """A network endpoint observed or inferred during recon.

    Dedup key is (method, url_template, sorted param_names) — see `key`.
    Mutable on purpose: status_codes / raw_examples / category accumulate as the
    same template is seen multiple times.
    """

    method: str                       # GET / POST / ...
    url_template: str                 # normalized: /api/users/{id}
    raw_examples: list[str] = field(default_factory=list)   # a few concrete URLs
    param_names: tuple[str, ...] = ()                        # sorted query+body keys
    resource_type: str = "xhr"        # xhr | fetch | websocket | document | other
    status_codes: set[int] = field(default_factory=set)     # observed: {200, 401}
    source: str = "network"           # network | js_bundle | dom_attr
    category: str | None = None       # filled later by the LLM classifier

    # --- handoff facets (plan KE_HOACH §B) ----------------------------------
    # Neutral, OWASP-agnostic attributes derived deterministically by
    # store.facets.enrich_endpoint. The OWASP-checklist phase filters on these
    # to pull only the candidates relevant to each WSTG item (never re-scanning
    # the whole list). Defaults are safe so an un-enriched endpoint still exports.
    auth_required: bool = False       # saw 401/403 -> sits behind auth
    side_effect: str = "idempotent"   # idempotent (GET/HEAD) | mutating (POST/...)
    method_confidence: str = "observed"  # observed (seen on the wire) | inferred (guessed)
    has_path_params: bool = False     # template carries {id}/{uuid}/{slug}/...
    path_param_types: tuple[str, ...] = ()   # which placeholders appear
    accepts_body: bool = False        # mutating method or non-GET with body keys
    body_content_type: str = ""       # json | form | multipart (from request body)
    accepts_file: bool = False        # multipart body carrying a file -> upload test
    route_fragment: bool = False      # js-scraped router fragment (/add, /{id}) not a confirmed server endpoint
    equiv_class: str = ""             # "auth:METHOD path" — one rep per handler (host/query-insensitive)
    sibling_count: int = 0            # distinct concrete values at this template's {param} positions
    confidence: float = 1.0           # 0..1 derived from `source` strength

    def key(self) -> str:
        return f"{self.method.upper()} {self.url_template} {','.join(self.param_names)}"

    # Source strength: network traffic is the STRONGEST evidence an endpoint is
    # real (the app actually called it). A DOM attribute is weaker, and a regex
    # guess pulled from a JS bundle is the weakest (may be dead code / a template
    # fragment). When the same endpoint is seen multiple ways, keep the strongest.
    _SOURCE_RANK = {"network": 3, "dom_attr": 2, "js_bundle": 1}

    def merge(self, other: ApiEndpoint) -> None:
        """Fold another observation of the same endpoint into this one."""
        self.status_codes |= other.status_codes
        for ex in other.raw_examples:
            if ex not in self.raw_examples and len(self.raw_examples) < 5:
                self.raw_examples.append(ex)
        # Keep the strongest-evidence source label.
        if self._SOURCE_RANK.get(other.source, 0) > self._SOURCE_RANK.get(self.source, 0):
            self.source = other.source
        # A concrete request body content-type is stronger evidence than none.
        if other.body_content_type and not self.body_content_type:
            self.body_content_type = other.body_content_type
        if self.category is None and other.category is not None:
            self.category = other.category


@dataclass
class UiRoute:
    """A client-side (SPA) or server route discovered during the crawl."""

    path: str                         # / , /dashboard , #/settings
    template: str                     # normalized: /post/{slug}
    discovered_via: str = "link"      # link | pushState | hashchange | click
    triggers: list[str] = field(default_factory=list)   # ApiEndpoint.key()s fired here

    def key(self) -> str:
        return self.template


# Side-effect classification for forms — decides submit behavior (plan §5.3).
SIDE_EFFECT_IDEMPOTENT = "idempotent"   # GET search/filter — safe to submit
SIDE_EFFECT_MUTATING = "mutating"       # POST/PUT/DELETE/PATCH or sensitive fields
SIDE_EFFECT_UNKNOWN = "unknown"         # treat as mutating under --safe-mode


@dataclass
class FormSpec:
    """A form extracted from the DOM, plus how we decided to handle it."""

    action: str
    method: str                       # get / post (lowercased html attr)
    fields: list[dict] = field(default_factory=list)
    # each field dict: {tag,type,name,id,placeholder,required,options?}
    side_effect: str = SIDE_EFFECT_UNKNOWN
    auth_required: bool | None = None  # action sits behind a session (filled by enrich_form)
    ui_selector: str = ""             # stable selector to locate the form
    submit_selector: str = ""         # explicit submit control for virtual forms
    submitted: bool = False           # did we actually submit it?
    skip_reason: str | None = None    # why we did NOT submit (if applicable)
    filled_by: str = "none"           # none | heuristic | llm
    accepts_file: bool = False        # has a file input -> upload-test candidate
    category: str | None = None       # neutral role of the form's action target

    def key(self) -> str:
        names = ",".join(
            sorted(
                (f.get("name") or f.get("id") or f.get("selector") or "")
                for f in self.fields
            )
        )
        return f"{self.method.lower()} {self.action} [{names}]"


@dataclass
class ActionLog:
    """Record of an interaction we performed (for the report's audit trail)."""

    kind: str                         # click | submit | navigate
    target: str                       # selector / url / form key
    detail: str = ""                  # text/aria of the element, extra context
    performed: bool = True            # False if skipped (guard / safe-mode)
    reason: str = ""                  # why skipped, if performed is False
