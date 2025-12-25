from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webtraverse.core.accessibility import normalize_axtree_for_hash
from webtraverse.core.config import DriverConfig
from webtraverse.core.graph import ReplayGraph
from webtraverse.env import load_env
from webtraverse.pipeline.explorer import ReplayTreeExplorer
from webtraverse.policy import HeuristicPolicy


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(levelname)s] %(name)s: %(message)s",
    )


def _load_graph(graph_path: Path) -> ReplayGraph:
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    return ReplayGraph.from_dict(data)


def _load_node_meta(node_library: Path, node_id: int) -> Optional[Dict[str, Any]]:
    meta_path = node_library / f"node_{node_id}" / "meta.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _normalize_text_hash(text: str) -> str:
    return normalize_axtree_for_hash(text or "")


def _marker_terms() -> List[str]:
    return [
        "Shipments",
        "Credit Memos",
        "Invoices",
        "Orders",
        "Products",
        "Customers",
    ]


def _detect_markers(text: str) -> List[str]:
    markers = []
    for term in _marker_terms():
        if term in (text or ""):
            markers.append(term)
    return markers


def _pick_nodes(
    graph: ReplayGraph,
    node_library: Path,
    label_filter: Optional[str],
    max_nodes: int,
) -> List[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    picked: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    label_filter = (label_filter or "").lower()
    for node_id, node in sorted(graph.nodes.items()):
        meta = getattr(node, "metadata", {}) or {}
        replay_actions = meta.get("replay_actions") or []
        if not replay_actions:
            continue
        action_desc = (meta.get("action_desc_parent") or "").lower()
        if label_filter and label_filter not in action_desc:
            continue
        node_meta = _load_node_meta(node_library, node_id)
        if not node_meta:
            continue
        picked.append((node_id, meta, node_meta))
        if len(picked) >= max_nodes:
            break
    return picked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test base replay from fine-grained node pool.")
    parser.add_argument(
        "--graph",
        default="outputs/shopadmin_fine_only_smoke_v2/fine_grained/outward_graph.json",
        help="Fine-grained outward_graph.json path.",
    )
    parser.add_argument(
        "--node-library",
        default="outputs/shopadmin_fine_only_smoke_v2/node_library",
        help="Node library directory for the fine-grained run.",
    )
    parser.add_argument("--base-url", default="http://52.15.66.76:7780/admin")
    parser.add_argument("--storage-state", default=None)
    parser.add_argument(
        "--force-auto-login",
        action="store_true",
        help="Ignore provided storage_state and regenerate via auto_login.",
    )
    parser.add_argument("--label-filter", default=None, help="Filter replay nodes by action_desc_parent substring.")
    parser.add_argument("--max-nodes", type=int, default=3)
    parser.add_argument("--output-dir", default="outputs/base_from_fine_smoke")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    _setup_logging(args.log_level)

    graph_path = Path(args.graph)
    node_library = Path(args.node_library)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = _load_graph(graph_path)
    targets = _pick_nodes(graph, node_library, args.label_filter, args.max_nodes)
    if not targets:
        raise SystemExit("No replayable nodes found. Check label filter or input paths.")

    storage_state = None if args.force_auto_login else args.storage_state
    driver = DriverConfig(
        mode="scriptenv",
        storage_state=storage_state,
        timeout_ms=120000,
    ).build(base_url=args.base_url, auth_dir=Path("auth"))
    explorer = ReplayTreeExplorer(
        driver=driver,
        policy=HeuristicPolicy(per_page=1),
        max_depth=1,
        max_nodes=1,
        per_page=1,
        node_output_dir=output_dir / "node_library",
        require_ax_id=True,
        phase="base",
    )

    results: List[Dict[str, Any]] = []
    try:
        for node_id, node_meta, stored_meta in targets:
            node = graph.nodes[node_id]
            expected_hash = _normalize_text_hash(stored_meta.get("ax_tree_text") or "")
            expected_markers = _detect_markers(stored_meta.get("ax_tree_text") or "")
            obs = explorer._restore_node(node, driver)
            actual_hash = _normalize_text_hash(getattr(obs, "ax_tree_text", "") or "")
            actual_markers = _detect_markers(getattr(obs, "ax_tree_text", "") or "")
            marker_match = bool(set(expected_markers) & set(actual_markers)) if expected_markers else None
            results.append(
                {
                    "node_id": node_id,
                    "action_desc_parent": node_meta.get("action_desc_parent"),
                    "replay_steps": len(node_meta.get("replay_actions") or []),
                    "expected_url": node.url,
                    "restored_url": getattr(obs, "url", None),
                    "hash_match": expected_hash == actual_hash,
                    "expected_markers": expected_markers,
                    "actual_markers": actual_markers,
                    "marker_match": marker_match,
                }
            )
    finally:
        try:
            driver.close()
        except Exception:
            pass

    summary = {
        "graph": str(graph_path),
        "node_library": str(node_library),
        "tested": len(results),
        "matched": sum(1 for r in results if r["hash_match"]),
        "results": results,
    }
    (output_dir / "replay_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
