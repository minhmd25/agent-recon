"""Run-local UI state graph for auditability and novelty scheduling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

from .url_families import StateFingerprint, target_identity


def _short_hash(value: str) -> str:
    return sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:16]


@dataclass
class StateNode:
    id: str
    url: str
    family: str = ""
    state_signature: str = ""
    visited: bool = False
    visits: int = 0


@dataclass(frozen=True)
class StateEdge:
    source: str
    target: str
    kind: str
    detail: str = ""


class StateGraph:
    """Small lossless graph of discovered URLs, observed states, and actions."""

    def __init__(self) -> None:
        self._nodes: dict[str, StateNode] = {}
        self._edges: dict[tuple[str, str, str, str], StateEdge] = {}

    def _node(self, url: str) -> StateNode:
        canonical = target_identity(url)
        node_id = _short_hash(canonical)
        return self._nodes.setdefault(
            node_id, StateNode(id=node_id, url=canonical)
        )

    def add_edge(
        self,
        source_url: str,
        target_url: str,
        kind: str,
        detail: str = "",
    ) -> None:
        source = self._node(source_url)
        target = self._node(target_url)
        edge = StateEdge(
            source=source.id,
            target=target.id,
            kind=kind,
            detail=str(detail or "")[:240],
        )
        self._edges[(edge.source, edge.target, edge.kind, edge.detail)] = edge

    def record_state(
        self,
        url: str,
        family: tuple,
        fingerprint: StateFingerprint,
    ) -> None:
        node = self._node(url)
        node.family = repr(family)
        node.state_signature = _short_hash(
            node.family + "\n" + "\n".join(sorted(fingerprint.features))
        )
        node.visited = True
        node.visits += 1

    def export(self) -> dict:
        nodes = [asdict(node) for node in self._nodes.values()]
        edges = [asdict(edge) for edge in self._edges.values()]
        return {
            "stats": {
                "node_count": len(nodes),
                "visited_node_count": sum(node["visited"] for node in nodes),
                "edge_count": len(edges),
                "state_signature_count": len(
                    {
                        node["state_signature"]
                        for node in nodes
                        if node["state_signature"]
                    }
                ),
            },
            "nodes": nodes,
            "edges": edges,
        }
