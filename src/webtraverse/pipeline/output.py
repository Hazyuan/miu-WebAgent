from __future__ import annotations

import json
import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..llm.usage import collect_usage
from ..scripts.visualize_graph import HTML_TEMPLATE, build_payload, load_graph

logger = logging.getLogger(__name__)


def _write_nodes_edges(nodes_path: Path, edges_path: Path, graph, stage_name: Optional[str], add_stage_field: bool) -> None:
    with nodes_path.open("w", encoding="utf-8") as f:
        for n in graph.nodes.values():
            payload = n.__dict__.copy()
            if add_stage_field and stage_name:
                payload["stage"] = stage_name
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    with edges_path.open("w", encoding="utf-8") as f:
        for e in graph.edges:
            payload = dict(e)
            if add_stage_field and stage_name:
                payload["stage"] = stage_name
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def persist_stage_outputs(
    stage_dir: Path,
    stage_name: str,
    graph,
    policy,
    explorer,
    annotator=None,
    selection_meta: Optional[Dict[str, Any]] = None,
    url_state_index: Optional[Dict[int, Dict[str, int]]] = None,
    stats_filenames: Optional[Sequence[str]] = None,
    add_stage_field: bool = True,
    db_status: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Persist common artifacts for a stage or single-run CLI.
    - nodes.jsonl, edges.jsonl
    - stats.json (and optional aliases via stats_filenames)
    - selection.json (if provided)
    - url_state_index (added to stats if provided)
    - db_status.json (optional, mostly for CLI compatibility)
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = stage_dir / "nodes.jsonl"
    edges_path = stage_dir / "edges.jsonl"
    stats_filenames = list(stats_filenames) if stats_filenames else ["stats.json"]

    _write_nodes_edges(nodes_path, edges_path, graph, stage_name if add_stage_field else None, add_stage_field)

    avg_depth = sum(n.depth for n in graph.nodes.values()) / max(1, len(graph.nodes))
    usage = collect_usage(getattr(policy, "model", ""), components=[policy, annotator])
    stats = {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "avg_depth": avg_depth,
        "max_depth": max((n.depth for n in graph.nodes.values()), default=0),
        "llm_usage": usage.to_dict(),
        "selection_state": str(getattr(explorer, "selection_state_path", "")),
        "interrupted": bool(getattr(explorer, "_interrupted", False)),
    }
    stage_stats = getattr(explorer, "stage_stats", None)
    if isinstance(stage_stats, dict):
        stats["stage_stats"] = stage_stats
    if url_state_index is not None:
        stats["url_state_index"] = url_state_index
    if selection_meta:
        (stage_dir / "selection.json").write_text(json.dumps(selection_meta, indent=2), encoding="utf-8")
        stats["selection_meta"] = selection_meta
    for name in stats_filenames:
        (stage_dir / name).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if db_status is not None:
        (stage_dir / "db_status.json").write_text(json.dumps(db_status, indent=2), encoding="utf-8")
    return stats


def write_graph_html(graph_path: Path, html_path: Optional[Path] = None, layout: str = "force") -> None:
    """
    Build a visualization HTML alongside the graph.
    """
    html_path = html_path or (graph_path.parent / "graph.html")
    def _find_node_library_dir(start_dir: Path) -> Optional[Path]:
        cur = start_dir
        for _ in range(4):
            cand = cur / "node_library"
            if cand.exists():
                return cand
            if cur.parent == cur:
                break
            cur = cur.parent
        return None

    try:
        graph = load_graph(graph_path)
        payload = build_payload(graph)
        html = (
            HTML_TEMPLATE.replace("__NODES__", json.dumps(payload["nodes"]))
            .replace("__EDGES__", json.dumps(payload["edges"]))
            .replace("__LAYOUT__", layout)
        )
        html_path.write_text(html, encoding="utf-8")
        logger.info("Saved graph visualization to %s", html_path)
    except Exception as exc:
        logger.warning("Failed to generate graph visualization: %s", exc)


__all__ = ["persist_stage_outputs", "write_graph_html"]
