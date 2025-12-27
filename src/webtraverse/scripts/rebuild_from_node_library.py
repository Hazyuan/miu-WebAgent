from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure the project src/ is on sys.path when running as a script.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.graph import GraphNode, ReplayGraph
from scripts.visualize_graph import HTML_TEMPLATE, build_payload


def _load_nodes(node_dir: Path) -> Tuple[List[Dict], List[Dict], str]:
    """
    Load node_* artifacts (meta.json) and rebuild nodes/edges for a graph.
    Returns (nodes, edges, root_url).
    """
    metas = []
    for meta_path in sorted(node_dir.glob("node_*/meta.json"), key=lambda p: p.parent.name):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            metas.append(data)
        except Exception as exc:
            print(f"Skipping {meta_path}: {exc}")
            continue

    nodes: List[Dict] = []
    edges: List[Dict] = []
    root_url = ""
    for meta in metas:
        node_id = int(meta.get("node_id"))
        if node_id == 0:
            root_url = meta.get("url", "") or root_url
        node = {
            "node_id": node_id,
            "url": meta.get("url", ""),
            "dom_hash": meta.get("dom_hash", ""),
            "depth": meta.get("depth", 0),
            "parent_id": meta.get("parent_id"),
            "action_from_parent": meta.get("action_from_parent"),
            "storage_state": meta.get("storage_state"),
            "trace": meta.get("trace", []) or [],
            "metadata": meta.get("metadata", {}) or {},
        }
        nodes.append(node)
        if node["parent_id"] is not None:
            edges.append(
                {
                    "from": node["parent_id"],
                    "to": node_id,
                    "action": node["action_from_parent"],
                    "action_text": node["metadata"].get("action_desc_parent") or node["metadata"].get("action_desc"),
                    "ax_id": node["metadata"].get("ax_id_parent") or node["metadata"].get("ax_id"),
                    "selector": node["metadata"].get("selector"),
                    "xpath": node["metadata"].get("xpath"),
                    "target_url": node["metadata"].get("target_url"),
                }
            )
    nodes.sort(key=lambda n: n["node_id"])
    return nodes, edges, root_url


def _to_graph(nodes: List[Dict], edges: List[Dict], root_url: str) -> ReplayGraph:
    graph = ReplayGraph(root_url=root_url)
    max_id = -1
    for node in nodes:
        gn = GraphNode(
            node_id=node["node_id"],
            url=node.get("url", ""),
            dom_hash=node.get("dom_hash", ""),
            depth=node.get("depth", 0),
            parent_id=node.get("parent_id"),
            action_from_parent=node.get("action_from_parent"),
            storage_state=node.get("storage_state"),
            trace=node.get("trace", []) or [],
            metadata=node.get("metadata", {}) or {},
        )
        graph.nodes[gn.node_id] = gn
        max_id = max(max_id, gn.node_id)
    graph.edges = edges
    graph._next_id = max_id + 1
    return graph


def _persist_outputs(graph: ReplayGraph, output_dir: Path, layout: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = output_dir / "outward_graph.json"
    nodes_path = output_dir / "nodes.jsonl"
    edges_path = output_dir / "edges.jsonl"
    stats_path = output_dir / "stats.json"
    selection_path = output_dir / "selection_state.json"
    html_path = output_dir / "graph.html"

    graph_path.write_text(json.dumps(graph.to_dict(), indent=2), encoding="utf-8")
    with nodes_path.open("w", encoding="utf-8") as f:
        for node in graph.nodes.values():
            f.write(json.dumps(asdict(node), ensure_ascii=False) + "\n")
    with edges_path.open("w", encoding="utf-8") as f:
        for edge in graph.edges:
            f.write(json.dumps(edge, ensure_ascii=False) + "\n")

    avg_depth = sum(n.depth for n in graph.nodes.values()) / max(1, len(graph.nodes))
    stats = {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "avg_depth": avg_depth,
        "max_depth": max((n.depth for n in graph.nodes.values()), default=0),
        "selection_state": str(selection_path),
        "source": "node_library_rebuild",
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    selection_state = {"visit_counts": {}, "explored_hashes": [], "unclickable_hashes": []}
    selection_path.write_text(json.dumps(selection_state, indent=2), encoding="utf-8")

    payload = build_payload(graph.to_dict())
    html = (
        HTML_TEMPLATE.replace("__NODES__", json.dumps(payload["nodes"]))
        .replace("__EDGES__", json.dumps(payload["edges"]))
        .replace("__LAYOUT__", layout)
    )
    html_path.write_text(html, encoding="utf-8")
    print(f"Rebuilt graph saved to {graph_path}")
    print(f"Graph HTML saved to {html_path}")


def rebuild(node_dir: Path, output_dir: Path, layout: str = "force") -> None:
    nodes, edges, root_url = _load_nodes(node_dir)
    graph = _to_graph(nodes, edges, root_url)
    _persist_outputs(graph, output_dir, layout)


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild outward_graph.json and graph.html from a node_library directory."
    )
    parser.add_argument("--node-dir", required=True, help="Path to node_library directory containing node_*/meta.json")
    parser.add_argument(
        "--output-dir",
        required=False,
        default=None,
        help="Directory to write rebuilt artifacts. Defaults to <node_dir>/../rebuild_from_node_library (use --in-place to write alongside node_library).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write outputs next to node_library (i.e., its parent). If not set and --output-dir is omitted, a rebuild_from_node_library/ subdir is used to avoid overwriting originals.",
    )
    parser.add_argument(
        "--layout",
        choices=["force", "hierarchical"],
        default="force",
        help="Layout mode for the generated graph.html.",
    )
    args = parser.parse_args()

    def _resolve_path(raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        # Prefer repo root relative resolution if the path exists there.
        repo_candidate = (REPO_ROOT / p).resolve()
        if repo_candidate.exists():
            return repo_candidate
        return p.resolve()

    node_dir = _resolve_path(args.node_dir)
    if not node_dir.exists():
        raise SystemExit(f"--node-dir does not exist: {node_dir}")

    if args.output_dir:
        out_dir = _resolve_path(args.output_dir)
    elif args.in_place:
        out_dir = node_dir.parent
    else:
        out_dir = (node_dir.parent / "rebuild_from_node_library").resolve()
    print(f"Using node_dir={node_dir}")
    print(f"Writing rebuilt artifacts to {out_dir}")
    rebuild(node_dir, out_dir, layout=args.layout)


if __name__ == "__main__":
    main()
