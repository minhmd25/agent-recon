"""EndpointStore — dedup + accumulation hub for everything discovered.

Holds three separate collections (plan §3, §5 — UI routes vs API endpoints are
never merged): ApiEndpoint, UiRoute, FormSpec, plus an ActionLog audit trail.

Dedup is driven by the normalization engine. The store also maintains
`sibling_counts`: for every (path-prefix, segment-index) it counts distinct
values seen, so high-cardinality leaf positions can collapse to placeholders.
Browser-queue pruning is stricter and additionally requires UI-state consensus.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict
from urllib.parse import urlparse

from ..logsetup import get_logger
from .models import ActionLog, ApiEndpoint, FormSpec, UiRoute
from .normalize import is_static_asset, normalize_url, template_path

log = get_logger("net")


class EndpointStore:
    def __init__(
        self,
        max_distinct_per_segment: int = 12,
        spa_hash_routing: bool = True,
        ignored_crawl_query_params: tuple[str, ...] | list[str] = (),
        navigation_query_params: tuple[str, ...] | list[str] = (),
    ):
        self._api: dict[str, ApiEndpoint] = {}
        self._routes: dict[str, UiRoute] = {}
        self._forms: dict[str, FormSpec] = {}
        self._navigation_paths: set[str] = set()
        self.actions: list[ActionLog] = []
        self.max_distinct = max_distinct_per_segment
        self.spa_hash_routing = spa_hash_routing
        self.ignored_crawl_query_params = tuple(ignored_crawl_query_params)
        self.navigation_query_params = frozenset(navigation_query_params)
        # (path-prefix up to index) -> set of distinct values at that index
        self._segment_values: dict[int, defaultdict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        # A sibling context that has ever contained a non-leaf segment is a
        # structural namespace. Protect its leaf-looking siblings from being
        # collapsed solely by cardinality, without naming any route vocabulary.
        self._contexts_with_descendants: set[tuple[int, str]] = set()

    # ---- sibling counting (trap defense) -------------------------------------

    def _record_segments(self, path: str) -> None:
        """Feed a path's segments into the sibling-cardinality tracker."""
        segs = path.split("/")
        prefix = ""
        real_positions = [i for i, seg in enumerate(segs) if seg]
        last_real = real_positions[-1] if real_positions else -1
        for i, seg in enumerate(segs):
            if seg == "":
                prefix = prefix + "/"
                continue
            self._segment_values[i][prefix].add(seg)
            if i != last_real:
                self._contexts_with_descendants.add((i, prefix))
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

    def _protected_positions_for(self, path: str) -> set[int]:
        protected: set[int] = set()
        prefix = ""
        for i, seg in enumerate(path.split("/")):
            if not seg:
                prefix += "/"
                continue
            if (i, prefix) in self._contexts_with_descendants:
                protected.add(i)
            prefix = prefix.rstrip("/") + "/" + seg
        return protected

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
            protected_path_positions=self._protected_positions_for(path),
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
            drop_query_params=self.ignored_crawl_query_params,
            sibling_counts=self._sibling_counts_for(path),
            max_distinct=self.max_distinct,
            protected_path_positions=self._protected_positions_for(path),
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

        # Inferences without body details can corroborate a known signature.
        # Observed requests with an empty signature are distinct from requests
        # with parameters and must retain their own response evidence.
        same_endpoint = [
            item
            for item in self._api.values()
            if item.method == ep.method and item.url_template == ep.url_template
        ]
        if not ep.param_names and source not in {"network", "api_spec"} and same_endpoint:
            same_endpoint[0].merge(ep)
            return same_endpoint[0]
        if (
            len(same_endpoint) == 1
            and not same_endpoint[0].param_names
            and same_endpoint[0].source not in {"network", "api_spec"}
        ):
            weak = same_endpoint[0]
            del self._api[weak.key()]
            weak.param_names = ep.param_names
            weak.merge(ep)
            self._api[weak.key()] = weak
            return weak

        self._api[ep.key()] = ep
        # Stream actionable discoveries; navigation payloads and assets remain
        # available at debug level without drowning normal operator logs.
        writer = (
            log.debug
            if resource_type == "document"
            or self.is_navigation_endpoint(ep)
            or is_static_asset(url)
            else log.info
        )
        writer("+ %-4s %s  [%s]", ep.method, ep.url_template, source)
        return ep

    def attach_response(
        self,
        method: str,
        url: str,
        status: int,
        content_type: str = "",
        *,
        param_names: tuple[str, ...] | None = None,
    ) -> None:
        """Attach response evidence and identify UI payloads by MIME semantics."""
        template_url = self._normalize(url)
        media_type = content_type.split(";", 1)[0].strip().lower()
        for ep in self._api.values():
            if (
                ep.method == method.upper()
                and ep.url_template == template_url
                and (param_names is None or ep.param_names == param_names)
            ):
                ep.status_codes.add(status)
                if media_type:
                    ep.content_types.add(media_type)
                # Fetch/XHR is only a transport mechanism. HTML fragments and
                # component-stream payloads are UI navigation data, not API
                # endpoints. This is intentionally MIME-driven rather than a
                # framework query parameter or route-name allowlist.
                if ep.resource_type in {"fetch", "xhr"} and (
                    media_type.endswith("html")
                    or media_type.endswith("+html")
                    or media_type.endswith("/x-component")
                ):
                    ep.resource_type = "navigation"

    def attach_status(self, method: str, url: str, status: int) -> None:
        """Backward-compatible status-only response attachment."""
        self.attach_response(method, url, status)

    # ---- UI routes -----------------------------------------------------------

    def is_navigation_endpoint(self, ep: ApiEndpoint) -> bool:
        """Whether configured transport metadata marks an endpoint as navigation."""
        return bool(self.navigation_query_params.intersection(ep.param_names))

    def mark_navigation_url(self, url: str) -> None:
        """Record a URL discovered as browser/UI state without adding a route row."""
        path = urlparse(url).path
        if path:
            self._navigation_paths.add(path.rstrip("/") or "/")

    def _matches_discovered_navigation(self, ep: ApiEndpoint) -> bool:
        if ep.method != "GET" or ep.resource_type not in {"fetch", "xhr"}:
            return False
        if any("json" in content_type for content_type in ep.content_types):
            return False
        path = urlparse(ep.url_template).path.rstrip("/") or "/"
        candidates = set(self._navigation_paths)
        candidates.update(
            (urlparse(route.path).path.rstrip("/") or "/")
            for route in self._routes.values()
        )
        templates = {
            (urlparse(route.template).path.rstrip("/") or "/")
            for route in self._routes.values()
        }
        if path in candidates or path in templates:
            return True
        for template in templates:
            escaped = re.escape(template)
            pattern = re.sub(r"\\\{[^}]+\\\}", r"[^/]+", escaped)
            if re.fullmatch(pattern, path):
                return True
        return False

    def endpoint_kind(self, ep: ApiEndpoint) -> str:
        """Classify an endpoint for honest reporting without losing raw data.

        The store intentionally retains every observation, but a browser
        document, a framework navigation payload, and an API request are not
        equally useful. Target-specific transport parameters are declared in
        policy rather than named here. ``kind`` lets reports and CI use the
        right denominator while keeping the backwards-compatible flat list.
        """
        examples = ep.raw_examples or [ep.url_template]
        if any(is_static_asset(value) for value in examples):
            return "static_asset"
        if ep.resource_type == "document":
            return "document"
        if ep.resource_type == "navigation":
            return "navigation"
        if self.is_navigation_endpoint(ep):
            return "navigation"
        if self._matches_discovered_navigation(ep):
            return "navigation"
        if "network" in ep.sources or "api_spec" in ep.sources:
            return "api"
        return "candidate"

    # Backwards-compatible private name for callers/tests written before the
    # kind classifier became part of the enrichment boundary.
    def _endpoint_kind(self, ep: ApiEndpoint) -> str:
        return self.endpoint_kind(ep)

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
                protected_positions=self._protected_positions_for(seg_source),
            )
            return "#" + tmpl
        base = parts.path or raw_path
        self._record_segments(base)
        return template_path(
            base,
            sibling_counts=self._sibling_counts_for(base),
            max_distinct=self.max_distinct,
            protected_positions=self._protected_positions_for(base),
        )

    def add_route(
        self,
        path: str,
        *,
        discovered_via: str = "link",
        triggers: list[str] | tuple[str, ...] = (),
    ) -> UiRoute:
        self.mark_navigation_url(path)
        tmpl = self._route_template(path)
        route = UiRoute(
            path=path,
            template=tmpl,
            discovered_via=discovered_via,
            triggers=list(dict.fromkeys(triggers)),
        )
        existing = self._routes.get(route.key())
        if existing:
            for trigger in route.triggers:
                if trigger not in existing.triggers:
                    existing.triggers.append(trigger)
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

    @staticmethod
    def _form_store_key(form: FormSpec) -> str:
        """Dedup forms rendered in shared site chrome across page routes."""
        selector = (form.ui_selector or "").lower()
        global_form = any(token in selector for token in ("header", "nav", "footer"))
        if not global_form:
            return form.key()
        names = ",".join(sorted(f.get("name", "") for f in form.fields))
        return f"global {form.method.lower()} {form.ui_selector} [{names}]"

    def add_form(self, form: FormSpec) -> FormSpec:
        key = self._form_store_key(form)
        existing = self._forms.get(key)
        if existing:
            return existing
        self._forms[key] = form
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

    @property
    def discovery_signal_count(self) -> int:
        """Count high-value discoveries used to stop low-yield UI clicking."""
        actionable = sum(
            self._endpoint_kind(endpoint) in {"api", "candidate"}
            for endpoint in self._api.values()
        )
        return actionable + len(self._routes) + len(self._forms)

    def export(self) -> dict:
        """Plain-dict snapshot for the reporter (sets -> sorted lists)."""
        def api_to_dict(ep: ApiEndpoint) -> dict:
            d = asdict(ep)
            d["status_codes"] = sorted(ep.status_codes)
            d["content_types"] = sorted(ep.content_types)
            d["operation_names"] = sorted(ep.operation_names)
            d["sources"] = sorted(ep.sources)
            d["param_names"] = list(ep.param_names)
            d["kind"] = self.endpoint_kind(ep)
            return d

        endpoints = [api_to_dict(e) for e in self._api.values()]
        kind_counts = defaultdict(int)
        for endpoint in endpoints:
            kind_counts[endpoint["kind"]] += 1

        return {
            "api_endpoints": endpoints,
            "routes": [asdict(r) for r in self._routes.values()],
            "forms": [asdict(f) for f in self._forms.values()],
            "actions": [asdict(a) for a in self.actions],
            "stats": {
                # ``api_count`` is now the actionable API inventory rather than
                # every URL the browser happened to touch. ``surface_count``
                # preserves the old raw total for consumers that need it.
                "api_count": kind_counts["api"],
                "candidate_count": kind_counts["candidate"],
                "document_count": kind_counts["document"],
                "navigation_count": kind_counts["navigation"],
                "static_asset_count": kind_counts["static_asset"],
                "surface_count": len(self._api),
                "successful_count": sum(
                    endpoint["kind"] == "api"
                    and any(200 <= status < 300 for status in endpoint["status_codes"])
                    for endpoint in endpoints
                ),
                "blocked_count": sum(
                    endpoint["kind"] == "api"
                    and any(
                        status in {401, 403, 429, 503, 708}
                        for status in endpoint["status_codes"]
                    )
                    for endpoint in endpoints
                ),
                "successful_surface_count": sum(
                    any(200 <= status < 300 for status in endpoint["status_codes"])
                    for endpoint in endpoints
                ),
                "blocked_surface_count": sum(
                    any(
                        status in {401, 403, 429, 503, 708}
                        for status in endpoint["status_codes"]
                    )
                    for endpoint in endpoints
                ),
                "route_count": len(self._routes),
                "form_count": len(self._forms),
                "action_count": len(self.actions),
            },
        }
