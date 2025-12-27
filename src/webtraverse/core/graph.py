from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class GraphNode:
    node_id: int
    url: str
    dom_hash: str
    depth: int
    parent_id: Optional[int] = None
    action_from_parent: Optional[str] = None
    storage_state: Optional[Any] = None
    trace: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReplayGraph:
    def __init__(self, root_url: str):
        self.root_url = root_url
        self.nodes: Dict[int, GraphNode] = {}
        self.edges: List[Dict[str, Any]] = []
        self._edge_keys = set()
        self._next_id = 0

    def add_node(
        self,
        url: str,
        dom_hash: str,
        depth: int,
        parent_id: Optional[int],
        action_from_parent: Optional[str],
        storage_state: Optional[Any],
        trace: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        node_id = self._next_id
        self._next_id += 1
        node = GraphNode(
            node_id=node_id,
            url=url,
            dom_hash=dom_hash,
            depth=depth,
            parent_id=parent_id,
            action_from_parent=action_from_parent,
            storage_state=storage_state,
            trace=trace,
            metadata=metadata or {},
        )
        self.nodes[node_id] = node
        if parent_id is not None:
            key = (parent_id, node_id, action_from_parent or "")
            if key not in self._edge_keys:
                self._edge_keys.add(key)
                self.edges.append(
                    {
                        "from": parent_id,
                        "to": node_id,
                        "action": action_from_parent,
                    }
                )
        return node_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_url": self.root_url,
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": self.edges,
        }

    def save(self, path: Path) -> None:
        self.dedup_edges()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def dedup_edges(self) -> None:
        """
        Best-effort edge dedup:
        1) unique by (from, to, action_text/selector/action) keeping one with target_url if available.
        2) collapse to one edge per (from, to) (prefer with target_url, then stable).
        """
        by_key = {}
        for e in self.edges:
            key = (e.get("from"), e.get("to"), e.get("action") or e.get("selector") or e.get("action_text") or "")
            cur = by_key.get(key)
            if cur is None or (not cur.get("target_url") and e.get("target_url")):
                by_key[key] = e
        by_pair = {}
        for e in by_key.values():
            pair = (e.get("from"), e.get("to"))
            cur = by_pair.get(pair)
            if cur is None or (not cur.get("target_url") and e.get("target_url")):
                by_pair[pair] = e
        self.edges = list(by_pair.values())
        self._edge_keys = set(
            (e.get("from"), e.get("to"), e.get("action") or e.get("selector") or e.get("action_text") or "")
            for e in self.edges
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReplayGraph":
        graph = cls(root_url=data.get("root_url", ""))
        max_id = -1
        for node_data in data.get("nodes", []):
            node = GraphNode(**node_data)
            graph.nodes[node.node_id] = node
            if node.node_id > max_id:
                max_id = node.node_id
        graph.edges = []
        for e in data.get("edges", []):
            key = (e.get("from"), e.get("to"), e.get("action") or e.get("selector") or e.get("action_text") or "")
            if key in graph._edge_keys:
                continue
            graph._edge_keys.add(key)
            graph.edges.append(e)
        graph._next_id = max_id + 1
        return graph
