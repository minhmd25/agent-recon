"""Deterministic extraction from API discovery documents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree


@dataclass(frozen=True)
class DeclaredEndpoint:
    method: str
    url: str
    param_names: tuple[str, ...] = ()


_HTTP_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}


def _mapping(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        try:
            import yaml

            value = yaml.safe_load(text)
        except Exception:
            return None
    return value if isinstance(value, dict) else None


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _render_server_url(server: dict) -> str:
    raw = str(server.get("url") or "")
    variables = server.get("variables")
    if not isinstance(variables, dict):
        variables = {}

    def replace(match: re.Match) -> str:
        item = variables.get(match.group(1))
        if isinstance(item, dict) and "default" in item:
            return str(item["default"])
        return ""

    return re.sub(r"\{([^{}]+)\}", replace, raw)


def _api_base(spec: dict, document_url: str) -> str:
    servers = spec.get("servers")
    if isinstance(servers, list) and servers and isinstance(servers[0], dict):
        rendered = _render_server_url(servers[0])
        if rendered:
            return urljoin(document_url, rendered)

    if spec.get("swagger"):
        parts = urlsplit(document_url)
        schemes = spec.get("schemes") or []
        scheme = str(schemes[0]) if schemes else parts.scheme
        host = str(spec.get("host") or parts.netloc)
        base_path = str(spec.get("basePath") or "")
        return urlunsplit((scheme, host, base_path, "", ""))

    return _origin(document_url)


def _join_api_path(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def _parameter_names(items: object) -> set[str]:
    names: set[str] = set()
    if not isinstance(items, list):
        return names
    for item in items:
        # EndpointStore keys model query/body fields. Path params already live in
        # the URL template and headers are not part of runtime keys; including
        # either here would prevent a spec declaration merging with observation.
        if (
            isinstance(item, dict)
            and item.get("name")
            and item.get("in") in {"query", "body", "formData"}
        ):
            names.add(str(item["name"]))
    return names


def _request_body_names(operation: dict) -> set[str]:
    names: set[str] = set()
    body = operation.get("requestBody") or {}
    content = body.get("content") if isinstance(body, dict) else None
    if not isinstance(content, dict):
        return names
    for media in content.values():
        schema = media.get("schema") if isinstance(media, dict) else None
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(properties, dict):
            names.update(str(name) for name in properties)
    return names


def extract_openapi_endpoints(text: str, document_url: str) -> list[DeclaredEndpoint]:
    """Parse OpenAPI 3.x or Swagger 2.x paths; reject ordinary JSON/HTML."""
    spec = _mapping(text)
    if not spec or not (
        str(spec.get("openapi", "")).startswith("3.") or str(spec.get("swagger")) == "2.0"
    ):
        return []
    paths = spec.get("paths")
    if not isinstance(paths, dict):
        return []

    base = _api_base(spec, document_url)
    found: list[DeclaredEndpoint] = []
    for path, path_item in paths.items():
        if not isinstance(path, str) or not path.startswith("/") or not isinstance(path_item, dict):
            continue
        shared = _parameter_names(path_item.get("parameters"))
        for method, operation in path_item.items():
            if method not in _HTTP_METHODS or not isinstance(operation, dict):
                continue
            names = set(shared)
            names.update(_parameter_names(operation.get("parameters")))
            names.update(_request_body_names(operation))
            found.append(
                DeclaredEndpoint(
                    method=method.upper(),
                    url=_join_api_path(base, path),
                    param_names=tuple(sorted(names)),
                )
            )
    return found


def extract_sitemap(text: str) -> tuple[str, list[str]]:
    """Return (urlset|sitemapindex, locations), or an empty result if invalid."""
    try:
        root = ElementTree.fromstring(text)
    except (TypeError, ElementTree.ParseError):
        return "", []
    kind = root.tag.rsplit("}", 1)[-1].lower()
    if kind not in {"urlset", "sitemapindex"}:
        return "", []
    locations = [
        (element.text or "").strip()
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1].lower() == "loc" and (element.text or "").strip()
    ]
    return kind, locations


def extract_oidc_endpoints(text: str) -> list[DeclaredEndpoint]:
    """Extract well-known OpenID Connect endpoint URLs with their usual methods."""
    document = _mapping(text)
    if not document or not document.get("issuer"):
        return []
    methods = {
        "authorization_endpoint": "GET",
        "jwks_uri": "GET",
        "userinfo_endpoint": "GET",
        "end_session_endpoint": "GET",
        "token_endpoint": "POST",
        "registration_endpoint": "POST",
        "introspection_endpoint": "POST",
        "revocation_endpoint": "POST",
        "device_authorization_endpoint": "POST",
        "pushed_authorization_request_endpoint": "POST",
    }
    return [
        DeclaredEndpoint(method, str(document[key]))
        for key, method in methods.items()
        if document.get(key)
    ]


def looks_like_graphql(text: str) -> bool:
    """Conservative recognition for a GraphQL response or interactive console."""
    document = _mapping(text)
    if document:
        errors = document.get("errors")
        if isinstance(errors, list):
            for error in errors:
                message = error.get("message") if isinstance(error, dict) else None
                if isinstance(message, str) and re.search(r"\b(?:graphql|query required)\b", message, re.I):
                    return True
    lowered = (text or "").lower()
    return "graphiql" in lowered or "graphql playground" in lowered
