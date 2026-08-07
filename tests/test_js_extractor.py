"""Method-aware JavaScript endpoint extraction tests."""

from recon_agent.agent.js_extractor import (
    regex_extract_absolute_urls,
    regex_extract_endpoints,
    regex_extract_requests,
)


def test_infers_common_fetch_xhr_and_client_methods():
    source = """
      fetch('/api/read');
      fetch('/api/create', { method: 'POST', body: payload });
      xhr.open("PATCH", "/api/users/42");
      axios.delete('/api/items/7');
      client.put(`/api/profile`, data);
      fetch('https://api.example.test/v2/audit', {method: 'POST'});
    """

    assert regex_extract_requests(source, learned_namespaces={"/api"}) == [
        ("PATCH", "/api/users/42"),
        ("DELETE", "/api/items/7"),
        ("PUT", "/api/profile"),
        ("GET", "/api/read"),
        ("POST", "/api/create"),
        ("POST", "https://api.example.test/v2/audit"),
    ]


def test_client_variable_name_is_irrelevant_to_request_evidence():
    assert regex_extract_requests(
        "renamedTransport.post('/submit')", learned_namespaces={"/submit"}
    ) == [
        ("POST", "/submit")
    ]


def test_absolute_urls_and_json_api_paths_are_retained():
    source = """
      const remote = 'https://api.example.test/v1/users';
      const apiConfig = '/api/config.json';
      const staticConfig = '/static/config.json';
    """

    assert regex_extract_absolute_urls(source) == [
        "https://api.example.test/v1/users"
    ]
    paths = regex_extract_endpoints(source, learned_namespaces={"/api"})
    assert "/api/config.json" in paths
    assert "/static/config.json" not in paths


def test_generic_bundle_literals_need_request_context():
    source = """
      const schemaWords = ['/array', '/Workbook', '/models/some-model'];
      fetch('/togshop/flags');
      axios.post('/session/start', payload);
      const api = '/api/real-candidate';
    """

    assert regex_extract_endpoints(source) == []
    assert regex_extract_endpoints(
        source, learned_namespaces={"/api"}
    ) == ["/api/real-candidate"]
    assert regex_extract_requests(source, learned_namespaces={"/session"}) == [
        ("POST", "/session/start"),
        ("GET", "/togshop/flags"),
    ]


def test_loose_literals_follow_learned_structure_not_route_vocabulary():
    source = "const one='/protocol/items'; const two='/unseen/items';"

    assert regex_extract_endpoints(
        source, learned_namespaces={"/protocol"}
    ) == ["/protocol/items"]
