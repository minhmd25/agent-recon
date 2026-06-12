"""Catalog — the faceted, queryable view of a recon run (plan KE_HOACH §B.7).

`build_catalog()` is a pure transform of the store export into a slice-friendly
shape (endpoints keyed + grouped into equiv-classes, forms, routes, best-effort
form→endpoint edges, and summary counts). `ReconCatalog` loads that JSON back and
exposes purpose-oriented queries so the checklist agent retrieves only the
candidates it needs — never the whole list.

No database: a single JSON file plus in-memory dict indexes. At a few thousand
nodes this is instant; the storage engine was never the bottleneck (KE_HOACH §D).
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from urllib.parse import urlsplit

# Facet keys carried through from the enriched endpoint export.
_ENDPOINT_FACETS = (
    "method",
    "url_template",
    "category",
    "auth_required",
    "side_effect",
    "method_confidence",
    "has_path_params",
    "path_param_types",
    "accepts_body",
    "body_content_type",
    "accepts_file",
    "route_fragment",
    "equiv_class",
    "sibling_count",
    "param_names",
    "status_codes",
    "resource_type",
    "source",
    "confidence",
)


def _endpoint_key(ep: dict) -> str:
    """Stable key matching ApiEndpoint.key(): 'METHOD template p1,p2'."""
    params = ",".join(ep.get("param_names") or [])
    return f"{str(ep.get('method', '')).upper()} {ep.get('url_template', '')} {params}".rstrip()


def _path(url: str) -> str:
    try:
        p = urlsplit(url or "").path
    except Exception:
        return ""
    return (p.rstrip("/") or "/") if p else ""


def build_catalog(store_export: dict, target_profile: dict | None = None) -> dict:
    """Build the catalog dict from an EndpointStore.export() snapshot.

    Endpoints are expected to already carry handoff facets (store.facets.enrich).
    Missing facets default safely so a pre-enrichment export still produces a
    usable (if coarse) catalog.
    """
    raw_eps = store_export.get("api_endpoints", []) or []
    endpoints: list[dict] = []
    for ep in raw_eps:
        entry = {k: ep.get(k) for k in _ENDPOINT_FACETS}
        entry["key"] = _endpoint_key(ep)
        examples = ep.get("raw_examples") or []
        entry["raw_example"] = examples[0] if examples else ep.get("url_template")
        endpoints.append(entry)

    # equiv-class membership (groups query-param variants of one handler).
    equiv: dict[str, list[str]] = defaultdict(list)
    for e in endpoints:
        equiv[e.get("equiv_class") or e["key"]].append(e["key"])

    forms = store_export.get("forms", []) or []
    routes = store_export.get("routes", []) or []

    edges = _form_endpoint_edges(forms, endpoints)
    edges.extend(_route_endpoint_edges(routes, endpoints))

    counts = {
        "endpoints": len(endpoints),
        "forms": len(forms),
        "routes": len(routes),
        "equiv_classes": len(equiv),
        "by_category": dict(Counter(e.get("category") or "uncategorized" for e in endpoints)),
        "auth_required": sum(1 for e in endpoints if e.get("auth_required")),
        "mutating": sum(1 for e in endpoints if e.get("side_effect") == "mutating"),
        "with_path_params": sum(1 for e in endpoints if e.get("has_path_params")),
        "accepts_file_endpoints": sum(1 for e in endpoints if e.get("accepts_file")),
        "accepts_file_forms": sum(1 for f in forms if f.get("accepts_file")),
        "mutating_forms": sum(1 for f in forms if f.get("side_effect") == "mutating"),
        "auth_required_forms": sum(1 for f in forms if f.get("auth_required")),
    }

    return {
        "target_profile": target_profile or {},
        "endpoints": endpoints,
        "forms": forms,
        "routes": routes,
        "edges": edges,
        "equiv_classes": {k: v for k, v in equiv.items()},
        "counts": counts,
    }


def _form_endpoint_edges(forms: list[dict], endpoints: list[dict]) -> list[dict]:
    """Best-effort form→endpoint edges by matching the form action path.

    Native forms POST to the endpoint named in `action`; we link a form to any
    endpoint sharing its action path (method-compatible). Virtual SPA forms with
    no action don't match and simply get no edge — that's honest, not wrong.
    """
    by_path: dict[str, list[dict]] = defaultdict(list)
    for e in endpoints:
        by_path[_path(e.get("url_template", ""))].append(e)

    edges: list[dict] = []
    for f in forms:
        action = f.get("action") or ""
        fp = _path(action)
        if not fp:
            continue
        fmethod = str(f.get("method", "")).upper()
        for e in by_path.get(fp, []):
            emethod = str(e.get("method", "")).upper()
            if fmethod and emethod and fmethod != emethod:
                continue
            edges.append(
                {
                    "src_type": "form",
                    "src_key": f.get("action") or f.get("ui_selector") or "",
                    "rel": "submits_to",
                    "dst_type": "endpoint",
                    "dst_key": e["key"],
                }
            )
    return edges


def _route_endpoint_edges(routes: list[dict], endpoints: list[dict]) -> list[dict]:
    """route→endpoint edges from each route's recorded `triggers` (KE_HOACH §B.3).

    `triggers` holds ApiEndpoint.key()s fired while the crawler was on that
    route; we only emit edges whose endpoint key is actually in the catalog so a
    stale key never produces a dangling edge.
    """
    valid_keys = {e["key"] for e in endpoints if "key" in e}
    edges: list[dict] = []
    for r in routes:
        src = r.get("template") or r.get("path") or ""
        for key in r.get("triggers") or []:
            # Normalize to the catalog key convention (ApiEndpoint.key() leaves a
            # trailing space when there are no params; _endpoint_key rstrips it).
            key = str(key).rstrip()
            if key in valid_keys:
                edges.append(
                    {
                        "src_type": "route",
                        "src_key": src,
                        "rel": "triggers",
                        "dst_type": "endpoint",
                        "dst_key": key,
                    }
                )
    return edges


class ReconCatalog:
    """In-memory accessor over a built catalog + (optional) workplan.

    Load with `ReconCatalog.load(recon_dir)`; it reads catalog.json and, if
    present, workplan.json. All queries are dict lookups over prebuilt indexes.
    """

    CATALOG_FILE = "catalog.json"
    WORKPLAN_FILE = "workplan.json"

    def __init__(self, catalog: dict, workplan: dict | None = None):
        self._catalog = catalog or {}
        self._workplan = workplan or {}
        self._endpoints = self._catalog.get("endpoints", []) or []
        self._by_key = {e["key"]: e for e in self._endpoints if "key" in e}
        self._equiv = self._catalog.get("equiv_classes", {}) or {}

    # ---- loading -------------------------------------------------------------

    @classmethod
    def load(cls, recon_dir: str) -> ReconCatalog:
        catalog = _read_json(os.path.join(recon_dir, cls.CATALOG_FILE)) or {}
        workplan = _read_json(os.path.join(recon_dir, cls.WORKPLAN_FILE)) or {}
        return cls(catalog, workplan)

    # ---- accessors -----------------------------------------------------------

    def target_profile(self) -> dict:
        return self._catalog.get("target_profile", {}) or {}

    def counts(self) -> dict:
        return self._catalog.get("counts", {}) or {}

    def endpoint(self, key: str) -> dict | None:
        return self._by_key.get(key)

    def equiv_class(self, class_id: str) -> list[dict]:
        return [self._by_key[k] for k in self._equiv.get(class_id, []) if k in self._by_key]

    def forms(self) -> list[dict]:
        return self._catalog.get("forms", []) or []

    def routes(self) -> list[dict]:
        return self._catalog.get("routes", []) or []

    def edges(self, *, rel: str | None = None) -> list[dict]:
        """Catalog edges (form→endpoint, route→endpoint), optionally by relation."""
        all_edges = self._catalog.get("edges", []) or []
        if rel is None:
            return all_edges
        return [e for e in all_edges if e.get("rel") == rel]

    def triggered_by(self, route_key: str) -> list[dict]:
        """Endpoints fired while on a route (resolved route→endpoint edges)."""
        keys = [
            e["dst_key"]
            for e in self.edges(rel="triggers")
            if e.get("src_key") == route_key and e.get("dst_key") in self._by_key
        ]
        return [self._by_key[k] for k in keys]

    def search(
        self,
        *,
        category: str | None = None,
        auth_required: bool | None = None,
        mutating: bool | None = None,
        has_path_params: bool | None = None,
        accepts_body: bool | None = None,
        accepts_file: bool | None = None,
        route_fragment: bool | None = None,
        method: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Filter endpoints by facet — the 'query by purpose' primitive."""
        out = []
        for e in self._endpoints:
            if category is not None and (e.get("category") or "") != category:
                continue
            if route_fragment is not None and bool(e.get("route_fragment")) != route_fragment:
                continue
            if auth_required is not None and bool(e.get("auth_required")) != auth_required:
                continue
            if mutating is not None and (e.get("side_effect") == "mutating") != mutating:
                continue
            if has_path_params is not None and bool(e.get("has_path_params")) != has_path_params:
                continue
            if accepts_body is not None and bool(e.get("accepts_body")) != accepts_body:
                continue
            if accepts_file is not None and bool(e.get("accepts_file")) != accepts_file:
                continue
            if method is not None and str(e.get("method", "")).upper() != method.upper():
                continue
            out.append(e)
            if limit is not None and len(out) >= limit:
                break
        return out

    def workplan(self, wstg_id: str) -> list[dict]:
        """Pre-computed candidate list for one WSTG item (the agent's per-item slice)."""
        item = self._workplan.get(wstg_id) if isinstance(self._workplan, dict) else None
        if isinstance(item, dict):
            return item.get("targets", []) or []
        return []

    def toc(self) -> dict:
        """A compact table of contents for the agent's context (no full rows)."""
        return {
            "counts": self.counts(),
            "equiv_classes": len(self._equiv),
            "wstg_items": sorted(self._workplan.keys()) if isinstance(self._workplan, dict) else [],
        }


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
