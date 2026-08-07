"""State-graph export contracts."""

from recon_agent.browser.state_graph import StateGraph
from recon_agent.browser.url_families import StateFingerprint


def test_state_graph_records_discovery_state_and_interaction_edges():
    graph = StateGraph()
    graph.add_edge("https://x.test/", "https://x.test/panel", "live")
    graph.add_edge(
        "https://x.test/panel",
        "https://x.test/panel",
        "interaction",
        "button:nth-of-type(1)",
    )
    graph.record_state(
        "https://x.test/panel",
        ("x.test", ("panel",), ()),
        StateFingerprint(frozenset({"count:buttons:1"})),
    )

    exported = graph.export()

    assert exported["stats"] == {
        "node_count": 2,
        "visited_node_count": 1,
        "edge_count": 2,
        "state_signature_count": 1,
    }
    assert any(node["visited"] for node in exported["nodes"])


def test_state_graph_merges_equivalent_exact_url_spellings():
    graph = StateGraph()
    fingerprint = StateFingerprint(frozenset({"count:buttons:0"}))
    graph.add_edge(
        "HTTPS://X.TEST/panel/?b=2&a=1",
        "https://x.test/panel?a=1&b=2",
        "live",
    )
    graph.record_state(
        "https://x.test/panel?a=1&b=2",
        ("x.test", ("panel",), ("a", "b")),
        fingerprint,
    )

    exported = graph.export()
    assert exported["stats"]["node_count"] == 1
    assert exported["stats"]["visited_node_count"] == 1
