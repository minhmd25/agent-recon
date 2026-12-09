"""Discovery-document parsing tests."""

import json

from recon_agent.browser.doc_extract import (
    extract_oidc_endpoints,
    extract_openapi_endpoints,
    extract_sitemap,
    looks_like_graphql,
)


def test_extract_openapi_methods_servers_and_params():
    text = json.dumps(
        {
            "openapi": "3.0.3",
            "servers": [{"url": "/api/v1"}],
            "paths": {
                "/users/{id}": {
                    "parameters": [{"name": "id", "in": "path"}],
                    "get": {"parameters": [{"name": "expand", "in": "query"}]},
                    "post": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "properties": {"name": {}, "role": {}}
                                    }
                                }
                            }
                        }
                    },
                }
            },
        }
    )

    found = extract_openapi_endpoints(text, "https://example.test/openapi.json")

    assert [(item.method, item.url, item.param_names) for item in found] == [
        ("GET", "https://example.test/api/v1/users/{id}", ("expand",)),
        ("POST", "https://example.test/api/v1/users/{id}", ("name", "role")),
    ]


def test_rejects_html_fallback_as_openapi_and_sitemap():
    html = "<html><title>SPA</title></html>"
    assert extract_openapi_endpoints(html, "https://example.test/openapi.json") == []
    assert extract_sitemap(html) == ("", [])


def test_extract_sitemap_and_oidc():
    kind, urls = extract_sitemap(
        "<urlset><url><loc>https://example.test/a</loc></url></urlset>"
    )
    assert kind == "urlset"
    assert urls == ["https://example.test/a"]

    endpoints = extract_oidc_endpoints(
        json.dumps(
            {
                "issuer": "https://id.example.test",
                "authorization_endpoint": "https://id.example.test/authorize",
                "token_endpoint": "https://id.example.test/token",
            }
        )
    )
    assert [(item.method, item.url) for item in endpoints] == [
        ("GET", "https://id.example.test/authorize"),
        ("POST", "https://id.example.test/token"),
    ]


def test_graphql_recognition_is_conservative():
    assert looks_like_graphql('{"errors":[{"message":"query required"}]}') is True
    assert looks_like_graphql("<html>ordinary SPA</html>") is False
    assert looks_like_graphql('{"data": [{"id": 1}]}') is False
    assert looks_like_graphql('{"errors": [{"message": "Not found"}]}') is False
