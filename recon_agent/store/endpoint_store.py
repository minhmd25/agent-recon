"""EndpointStore — dedup + accumulation hub for everything discovered.

Holds three separate collections (plan §3, §5 — UI routes vs API endpoints are
never merged): ApiEndpoint, UiRoute, FormSpec, plus an ActionLog audit trail.

Dedup is driven by the normalization engine. The store also maintains
`sibling_counts`: for every (path-prefix, segment-index) it counts distinct
values seen, so high-cardinality positions collapse to {slug} on the fly — this
is what stops calendar / faceted-search / slug traps from exploding the crawl.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from urllib.parse import urlparse

from ..logsetup import get_logger
from .models import ActionLog, ApiEndpoint, FormSpec, UiRoute
from .normalize import normalize_url, template_path

log = get_logger("net")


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

    def _normalize(self, url: str) -> str:
        path = urlparse(url).path
        self._record_segments(path)
        return normalize_url(
            url,
            # Fragments are browser state and are never sent to an HTTP API.
            # They belong exclusively to crawl_key(), not endpoint identity.
            spa_hash_routing=False,
            drop_query_values=True,
            sibling_counts=self._sibling_counts_for(path),
            max_distinct=self.max_distinct,
        )

    def canonical_url(self, url: str) -> str:
        """Return the canonical API endpoint URL.

        Query values are intentionally removed so observations such as
        ``/search?q=one`` and ``/search?q=two`` merge into one API signature.
        """
        return self._normalize(url)

    def crawl_key(self, url: str) -> str:
        """Return a crawl-state key without collapsing query/hash state.

        API dedup and browser-state dedup have different semantics: query values
        and hash routes frequently select different SPA screens and therefore
        must remain distinct while crawling. Path IDs/slugs are still templated
        to retain the existing crawl-trap protection.
        """
        path = urlparse(url).path
        self._record_segments(path)
        return normalize_url(
            url,
            spa_hash_routing=self.spa_hash_routing,
            drop_query_values=False,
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
        operation_names: tuple[str, ...] = (),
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
            operation_names=set(operation_names),
            source=source,
            sources={source},
        )
        existing = self._api.get(ep.key())
        if existing:
            existing.merge(ep)
            return existing

        # Init-script observations intentionally carry no body details. Fold a
        # weak (no-param) observation into the richer network signature for the
        # same method/template instead of reporting a phantom duplicate. Keep
        # genuinely different non-empty parameter signatures distinct.
        same_endpoint = [
            item
            for item in self._api.values()
            if item.method == ep.method and item.url_template == ep.url_template
        ]
        if not ep.param_names and same_endpoint:
            same_endpoint[0].merge(ep)
            return same_endpoint[0]
        if len(same_endpoint) == 1 and not same_endpoint[0].param_names:
            weak = same_endpoint[0]
            del self._api[weak.key()]
            weak.param_names = ep.param_names
            weak.merge(ep)
            self._api[weak.key()] = weak
            return weak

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
            d["operation_names"] = sorted(ep.operation_names)
            d["sources"] = sorted(ep.sources)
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
