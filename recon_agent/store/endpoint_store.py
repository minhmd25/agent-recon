"""EndpointStore — dedup + accumulation hub for everything discovered.

Holds three separate collections (plan §3, §5 — UI routes vs API endpoints are
never merged): ApiEndpoint, UiRoute, FormSpec, plus an ActionLog audit trail.

Dedup is driven by the normalization engine. The store also maintains
per-segment distinct-value counts: for every (path-prefix, segment-index) it
counts distinct values seen, so high-cardinality positions collapse to {slug} on
the fly — this is what stops calendar / faceted-search / slug traps from
exploding the crawl. The same counts drive `variant_count` (the per-endpoint
"applies to N variants" annotation), measured only at parameter positions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from urllib.parse import urlparse

from ..logsetup import get_logger
from .models import ActionLog, ApiEndpoint, FormSpec, UiRoute
from .normalize import normalize_url, template_path

log = get_logger("net")


def _body_content_type(content_type: str | None) -> str:
    """Normalize a request Content-Type header to json | form | multipart | ''."""
    if not content_type:
        return ""
    ct = content_type.split(";", 1)[0].strip().lower()
    if ct == "application/json" or ct.endswith("+json"):
        return "json"
    if ct == "multipart/form-data":
        return "multipart"
    if ct == "application/x-www-form-urlencoded":
        return "form"
    return ""


class EndpointStore:
    def __init__(self, max_distinct_per_segment: int = 12, spa_hash_routing: bool = True):
        self._api: dict[str, ApiEndpoint] = {}
        self._routes: dict[str, UiRoute] = {}
        self._forms: dict[str, FormSpec] = {}
        self.actions: list[ActionLog] = []
        self.max_distinct = max_distinct_per_segment
        self.spa_hash_routing = spa_hash_routing
        # (path-prefix up to index) -> set of distinct values at that index
        self._segment_values: dict[int, defaultdict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

    # ---- sibling counting (trap defense) -------------------------------------

    def _record_segments(self, path: str) -> None:
        """Feed a path's segments into the sibling-cardinality tracker."""
        segs = path.split("/")
        prefix = ""
        for i, seg in enumerate(segs):
            if seg == "":
                prefix = prefix + "/"
                continue
            self._segment_values[i][prefix].add(seg)
            prefix = prefix.rstrip("/") + "/" + seg

    def _sibling_counts_for(self, path: str) -> dict[int, int]:
        """Distinct-value counts per segment index along this path's prefixes."""
        counts: dict[int, int] = {}
        segs = path.split("/")
        prefix = ""
        for i, seg in enumerate(segs):
            if seg == "":
                prefix = prefix + "/"
                continue
            counts[i] = len(self._segment_values[i].get(prefix, ()))
            prefix = prefix.rstrip("/") + "/" + seg
        return counts

    def variant_count(self, url_template: str, example_url: str) -> int:
        """Distinct concrete values seen at this template's parameter positions.

        `url_template` is the normalized template (with ``{id}``/``{slug}``/...
        placeholders); `example_url` is one concrete URL it was built from. We
        count distinct values ONLY at the segment indices that the template
        turned into a placeholder — i.e. the actual parameter positions — and
        return the largest such count.

        This is the trap-aware "applies to N variants" annotation. A fixed path
        with no placeholders has no parameter position, so it returns 0 — it does
        NOT pick up the top-level namespace's distinct-route-name count (the bug
        that made every endpoint report the same inflated number). Read-only.
        """
        from urllib.parse import urlparse

        # Compare on PATH segments of both: _sibling_counts_for indexes by the
        # path's split('/') (example's path), so the template must be reduced to
        # its path too or the placeholder indices won't line up with the counts.
        # urlparse(...).path returns the path for a full URL and the whole string
        # for a bare path, so it normalizes both template shapes without a guess.
        tmpl_segs = urlparse(url_template).path.split("/")
        path = urlparse(example_url).path
        counts = self._sibling_counts_for(path)
        param_counts = [
            counts.get(i, 0)
            for i, seg in enumerate(tmpl_segs)
            if seg.startswith("{") and seg.endswith("}")
        ]
        return max(param_counts, default=0)

    def _normalize(self, url: str) -> str:
        path = urlparse(url).path
        self._record_segments(path)
        return normalize_url(
            url,
            spa_hash_routing=self.spa_hash_routing,
            drop_query_values=True,
            sibling_counts=self._sibling_counts_for(path),
            max_distinct=self.max_distinct,
        )

    # ---- API endpoints -------------------------------------------------------

    def add_api(
        self,
        method: str,
        url: str,
        *,
        resource_type: str = "xhr",
        status: int | None = None,
        source: str = "network",
        param_names: tuple[str, ...] = (),
        content_type: str | None = None,
    ) -> ApiEndpoint:
        template_url = self._normalize(url)
        # Derive param_names deterministically so the dedup key is independent of
        # which caller created the endpoint: union of URL query keys (always) with
        # any caller-supplied body keys. Without this, the network path (which
        # passes query keys) and the init-script drain path (which passes none)
        # produce two different keys for the same endpoint.
        from urllib.parse import parse_qsl

        query_keys = {k for k, _ in parse_qsl(urlparse(url).query, keep_blank_values=True)}
        all_params = tuple(sorted(query_keys | set(param_names)))
        ep = ApiEndpoint(
            method=method.upper(),
            url_template=template_url,
            raw_examples=[url],
            param_names=all_params,
            resource_type=resource_type,
            status_codes={status} if status is not None else set(),
            source=source,
            body_content_type=_body_content_type(content_type),
        )
        existing = self._api.get(ep.key())
        if existing:
            existing.merge(ep)
            return existing
        self._api[ep.key()] = ep
        # Stream each genuinely-new endpoint so the operator sees discovery live.
        log.info("+ %-4s %s  [%s]", ep.method, ep.url_template, source)
        return ep

    def attach_status(self, method: str, url: str, status: int) -> None:
        """Best-effort: attach a response status to a matching endpoint."""
        template_url = self._normalize(url)
        for ep in self._api.values():
            if ep.method == method.upper() and ep.url_template == template_url:
                ep.status_codes.add(status)
                return

    def api_keys(self) -> set[str]:
        """Snapshot of current ApiEndpoint keys (for trigger-edge diffing)."""
        return set(self._api.keys())

    # ---- UI routes -----------------------------------------------------------

    def _route_template(self, raw_path: str) -> str:
        """Template a route string, handling hash routing.

        For a hash-routing SPA the fragment IS the route, so `/#/post/x` must
        template its fragment (-> `#/post/{slug}`), not its path (which is just
        `/` and would collapse every hash route into one). Non-hash routes
        template their path normally.
        """
        from urllib.parse import urlsplit

        parts = urlsplit(raw_path)
        if parts.fragment:
            frag = parts.fragment
            seg_source = frag if frag.startswith("/") else "/" + frag
            self._record_segments(seg_source)
            tmpl = template_path(
                seg_source,
                sibling_counts=self._sibling_counts_for(seg_source),
                max_distinct=self.max_distinct,
            )
            return "#" + tmpl
        base = parts.path or raw_path
        self._record_segments(base)
        return template_path(
            base,
            sibling_counts=self._sibling_counts_for(base),
            max_distinct=self.max_distinct,
        )

    def add_route(self, path: str, *, discovered_via: str = "link") -> UiRoute:
        tmpl = self._route_template(path)
        route = UiRoute(path=path, template=tmpl, discovered_via=discovered_via)
        existing = self._routes.get(route.key())
        if existing:
            return existing
        self._routes[route.key()] = route
        log.info("route %s  (via %s)", tmpl, discovered_via)
        return route

    def has_route(self, path: str) -> bool:
        # Templating mutates sibling state; compute without recording by using a
        # read-only pass. Re-recording the same segments is idempotent (sets),
        # so calling _route_template is safe here too.
        return self._route_template(path) in self._routes

    def record_triggers(self, route_template: str, endpoint_keys: set[str]) -> None:
        """Attach the API endpoints fired while on `route_template` to its route.

        This is the `route → triggers → endpoint` edge (KE_HOACH §B.3): no
        backend can rebuild an edge that wasn't recorded at crawl time. Keys are
        ApiEndpoint.key()s; deduped and order-stable.
        """
        route = self._routes.get(route_template)
        if route is None or not endpoint_keys:
            return
        existing = set(route.triggers)
        for k in sorted(endpoint_keys):
            if k not in existing:
                route.triggers.append(k)
                existing.add(k)

    def record_triggers_for_path(self, path: str, endpoint_keys: set[str]) -> None:
        """Record trigger edges for a raw route path (templates it first).

        No-op if the path doesn't correspond to a stored UiRoute (e.g. a plain
        full-page target that was never recorded as an SPA route) — honest, not
        wrong: we only edge routes we actually track.
        """
        self.record_triggers(self._route_template(path), endpoint_keys)

    # ---- Forms ---------------------------------------------------------------

    def add_form(self, form: FormSpec) -> FormSpec:
        existing = self._forms.get(form.key())
        if existing:
            return existing
        self._forms[form.key()] = form
        return form

    # ---- Audit ---------------------------------------------------------------

    def log_action(self, action: ActionLog) -> None:
        self.actions.append(action)

    # ---- Access / export -----------------------------------------------------

    @property
    def api_endpoints(self) -> list[ApiEndpoint]:
        return list(self._api.values())

    @property
    def routes(self) -> list[UiRoute]:
        return list(self._routes.values())

    @property
    def forms(self) -> list[FormSpec]:
        return list(self._forms.values())

    def export(self) -> dict:
        """Plain-dict snapshot for the reporter (sets -> sorted lists)."""
        def api_to_dict(ep: ApiEndpoint) -> dict:
            d = asdict(ep)
            d["status_codes"] = sorted(ep.status_codes)
            d["param_names"] = list(ep.param_names)
            return d

        return {
            "api_endpoints": [api_to_dict(e) for e in self._api.values()],
            "routes": [asdict(r) for r in self._routes.values()],
            "forms": [asdict(f) for f in self._forms.values()],
            "actions": [asdict(a) for a in self.actions],
            "stats": {
                "api_count": len(self._api),
                "route_count": len(self._routes),
                "form_count": len(self._forms),
                "action_count": len(self.actions),
            },
        }
