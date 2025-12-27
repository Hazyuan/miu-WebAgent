from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple


@dataclass
class NodePayload:
    node_id: int
    url: str
    depth: int
    trace: List[str]
    metadata: Dict[str, Any]
    html: str
    ax_tree_text: str


def load_graph(graph_path: Path) -> Dict[str, Any]:
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = {int(n["node_id"]): n for n in data.get("nodes", [])}
    edges = data.get("edges", [])
    return {"nodes": nodes, "edges": edges, "root_url": data.get("root_url", "")}


def load_node_library(node_dir: Path, nodes: Dict[int, Any]) -> Dict[int, NodePayload]:
    library: Dict[int, NodePayload] = {}
    for node_id, n in nodes.items():
        meta_path = node_dir / f"node_{node_id}" / "meta.json"
        html_path = node_dir / f"node_{node_id}" / "page.html"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        html = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
        ax_text = meta.get("ax_tree_text") or ""
        library[node_id] = NodePayload(
            node_id=node_id,
            url=meta.get("url") or n.get("url") or "",
            depth=int(meta.get("depth", n.get("depth", 0)) or 0),
            trace=meta.get("trace") or n.get("trace") or [],
            metadata=meta.get("metadata") or n.get("metadata") or {},
            html=html,
            ax_tree_text=ax_text,
        )
    return library


def _build_adjacency(edges: List[Dict[str, Any]]) -> Dict[int, List[int]]:
    adj: Dict[int, List[int]] = {}
    for e in edges:
        src = int(e.get("from", -1))
        tgt = int(e.get("to", -1))
        if src < 0 or tgt < 0:
            continue
        adj.setdefault(src, []).append(tgt)
    return adj


def summarize_trace(trace: List[str], max_bullets: int = 12) -> str:
    if not trace:
        return "(empty trace)"
    bullets = trace[-max_bullets:]
    return "\n".join(f"- {t}" for t in bullets)


def _final_hint(node: NodePayload) -> str:
    meta = node.metadata or {}
    hints = []
    if meta.get("qa"):
        first_q = meta["qa"][0]
        if isinstance(first_q, dict):
            hints.append(str(first_q.get("q") or ""))
            hints.append(str(first_q.get("a") or ""))
    if meta.get("page_tasks"):
        hints.append(json.dumps(meta.get("page_tasks"), ensure_ascii=False))
    hints.append(node.url)
    return "\n".join([h for h in hints if h])


def sample_composite_paths(
    nodes: Dict[int, NodePayload],
    edges: List[Dict[str, Any]],
    depth_range: Tuple[int, int] = (3, 10),
    limit: int = 50,
    trace_summary_max_steps: int = 12,
) -> Generator[Dict[str, Any], None, None]:
    """
    Yield root->leaf paths within depth range.
    """
    adj = _build_adjacency(edges)
    min_d, max_d = depth_range

    def dfs(node_id: int, path: List[int]):
        if len(path) > max_d or len(path) > limit * 2:
            return
        children = adj.get(node_id, [])
        if not children:
            yield path
            return
        for c in children:
            yield from dfs(c, path + [c])

    root_id = 0 if 0 in nodes else (min(nodes.keys()) if nodes else 0)
    for path in dfs(root_id, [root_id]):
        if len(path) < min_d or len(path) > max_d:
            continue
        if limit <= 0:
            break
        limit -= 1
        payload_nodes = [nodes[nid] for nid in path if nid in nodes]
        if not payload_nodes:
            continue
        final = payload_nodes[-1]
        trace_summary = summarize_trace(final.trace, max_bullets=trace_summary_max_steps)
        yield {
            "node_ids": path,
            "nodes": payload_nodes,
            "trace_summary": trace_summary,
            "final_hint": _final_hint(final),
        }


def iter_atomic_edges(nodes: Dict[int, NodePayload], edges: List[Dict[str, Any]], limit: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    count = 0
    for e in edges:
        src = int(e.get("from", -1))
        tgt = int(e.get("to", -1))
        if src not in nodes or tgt not in nodes:
            continue
        parent = nodes[src]
        child = nodes[tgt]
        action_desc = (
            e.get("action")
            or child.metadata.get("action_desc_parent")
            or child.metadata.get("action_desc")
            or child.metadata.get("action_template_parent")
            or child.metadata.get("action_template")
            or ""
        )
        payload = {
            "parent": parent,
            "child": child,
            "edge": e,
            "action": {
                "action_template_parent": child.metadata.get("action_template_parent")
                or child.metadata.get("action_template")
                or action_desc,
                "action_desc_parent": child.metadata.get("action_desc_parent")
                or child.metadata.get("action_desc")
                or action_desc,
                "action_template": child.metadata.get("action_template_parent")
                or child.metadata.get("action_template")
                or action_desc,
                "action_desc": child.metadata.get("action_desc_parent")
                or child.metadata.get("action_desc")
                or action_desc,
                "action_type": child.metadata.get("action_type"),
                "selector": child.metadata.get("selector"),
                "xpath": child.metadata.get("xpath"),
                "target_url": child.metadata.get("target_url"),
                "ax_id_parent": child.metadata.get("ax_id_parent") or child.metadata.get("ax_id"),
                "ax_id": child.metadata.get("ax_id_parent") or child.metadata.get("ax_id"),
            },
        }
        yield payload
        count += 1
        if limit is not None and count >= limit:
            break
