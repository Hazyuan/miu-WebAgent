from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from ..core.config import AnnotateConfig, DriverConfig, ExploreConfig, PolicyConfig
from ..core import ReplayGraph
from .explorer import ReplayTreeExplorer
from ..prompts import PromptManager
from .fine_grained import SeedNode, load_seed_graph, select_frontier_diverse, select_all_diverse
from ..scripts.visualize_graph import HTML_TEMPLATE, build_payload, load_graph

logger = logging.getLogger(__name__)


def _default_run_id(base_url: str) -> str:
    parsed = urlparse(base_url)
    host = parsed.netloc or parsed.path.split("/")[0]
    slug = host.replace(":", "_").replace("/", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{stamp}"


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - import error
        raise RuntimeError("PyYAML is required for --config usage.") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _coerce_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except Exception:
        return raw


def _set_by_path(cfg: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur: Any = cfg
    for part in parts[:-1]:
        if part.isdigit():
            idx = int(part)
            while len(cur) <= idx:
                cur.append({})
            cur = cur[idx]
        else:
            if part not in cur or not isinstance(cur[part], (dict, list)):
                cur[part] = {}
            cur = cur[part]
    last = parts[-1]
    if last.isdigit():
        idx = int(last)
        while len(cur) <= idx:
            cur.append(None)
        cur[idx] = value
    else:
        cur[last] = value


def load_run_config(path: Path, overrides: Optional[List[str]] = None) -> Dict[str, Any]:
    cfg = _load_yaml(path)
    for item in overrides or []:
        if "=" not in item:
            continue
        key, raw_val = item.split("=", 1)
        _set_by_path(cfg, key.strip(), _coerce_value(raw_val.strip()))
    return cfg


def _build_prompt_manager(args: Dict[str, Any]) -> Optional[PromptManager]:
    prompts_dir = args.get("prompts_dir") or "src/webtraverse/prompts/templates"
    overrides = args.get("prompt_overrides")
    site = args.get("prompt_site")
    try:
        return PromptManager.from_root(
            root=Path(prompts_dir).parent.parent,
            overrides_path=Path(overrides) if overrides else None,
            site=site,
        )
    except Exception as exc:
        logger.warning("Failed to load PromptManager, continuing without overrides: %s", exc)
        return None


def _persist_stage_outputs(
    stage_dir: Path,
    stage_name: str,
    graph,
    policy,
    explorer,
    selection_meta: Optional[Dict[str, Any]] = None,
    url_state_index: Optional[Dict[int, Dict[str, int]]] = None,
) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = stage_dir / "nodes.jsonl"
    edges_path = stage_dir / "edges.jsonl"
    stats_path = stage_dir / "stats.json"
    selection_path = stage_dir / "selection.json"

    with nodes_path.open("w", encoding="utf-8") as f:
        for n in graph.nodes.values():
            payload = n.__dict__.copy()
            payload["stage"] = stage_name
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    with edges_path.open("w", encoding="utf-8") as f:
        for e in graph.edges:
            payload = dict(e)
            payload["stage"] = stage_name
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    avg_depth = sum(n.depth for n in graph.nodes.values()) / max(1, len(graph.nodes))
    gpt_usage = {}
    if hasattr(policy, "total_prompt_tokens"):
        gpt_usage = {
            "prompt_tokens": getattr(policy, "total_prompt_tokens", 0),
            "completion_tokens": getattr(policy, "total_completion_tokens", 0),
            "call_count": getattr(policy, "call_count", 0),
        }
    estimated_cost = 0.0
    if hasattr(policy, "model"):
        estimated_cost = ReplayTreeExplorer._estimate_cost(
            getattr(policy, "model", ""),
            getattr(policy, "total_prompt_tokens", 0),
            getattr(policy, "total_completion_tokens", 0),
        )
    stats = {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "avg_depth": avg_depth,
        "max_depth": max((n.depth for n in graph.nodes.values()), default=0),
        "gpt_usage": gpt_usage,
        "estimated_cost": estimated_cost,
        "selection_state": str(getattr(explorer, "selection_state_path", "")),
    }
    stage_stats = getattr(explorer, "stage_stats", None)
    if isinstance(stage_stats, dict):
        stats["stage_stats"] = stage_stats
    if url_state_index is not None:
        stats["url_state_index"] = url_state_index
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if selection_meta:
        selection_path.write_text(json.dumps(selection_meta, indent=2), encoding="utf-8")


def _write_graph_html(graph_path: Path, html_path: Path) -> None:
    try:
        graph = load_graph(graph_path)
        payload = build_payload(graph)
        html = (
            HTML_TEMPLATE.replace("__NODES__", json.dumps(payload["nodes"]))
            .replace("__EDGES__", json.dumps(payload["edges"]))
            .replace("__LAYOUT__", "force")
        )
        html_path.write_text(html, encoding="utf-8")
        logger.info("Saved graph visualization to %s", html_path)
    except Exception as exc:
        logger.warning("Failed to generate graph visualization: %s", exc)


def _load_visit_counts(seed_graph_path: Path) -> Dict[str, int]:
    selection_state = seed_graph_path.parent / "selection_state.json"
    if not selection_state.exists():
        return {}
    try:
        data = json.loads(selection_state.read_text(encoding="utf-8"))
        return data.get("visit_counts", {}) or {}
    except Exception:
        return {}


def _pick_seeds(seed_graph_path: Path, selector: str, limit: int, visit_counts: Dict[str, int]) -> List[SeedNode]:
    graph = load_seed_graph(seed_graph_path)
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    if selector == "frontier_diverse":
        return select_frontier_diverse(nodes, edges, limit, visit_counts)
    if selector == "all_diverse":
        return select_all_diverse(nodes, limit, visit_counts)
    if selector == "frontier":
        return select_frontier_diverse(nodes, edges, limit, visit_counts)
    if selector == "leaf":
        out_degree = {}
        for e in edges:
            out_degree[e["from"]] = out_degree.get(e["from"], 0) + 1
        leaves = [n for n in nodes if out_degree.get(n.get("node_id", -1), 0) == 0]
        seeds = [
            SeedNode(
                source_node_id=int(n.get("node_id", -1)),
                url=n.get("url", ""),
                storage_state=n.get("storage_state"),
                trace=list(n.get("trace") or []),
                depth=int(n.get("depth", 0)),
            )
            for n in leaves[:limit]
        ]
        return seeds
    return select_frontier_diverse(nodes, edges, limit, visit_counts)


def run_staged(config: Dict[str, Any]) -> None:
    run_cfg = config.get("run") or {}
    stages = run_cfg.get("stages") or []
    if not stages:
        raise ValueError("No stages provided in config.")
    base_url = run_cfg.get("base_url") or ""
    output_root = run_cfg.get("output_root") or "outputs"
    run_id = run_cfg.get("run_id") or _default_run_id(base_url)
    driver_cfg = run_cfg.get("driver") or {}
    annotate_cfg = run_cfg.get("annotate") or {}
    prompts_cfg = run_cfg.get("prompts") or {}
    pm_shared = _build_prompt_manager(prompts_cfg)

    for stage in stages:
        stage_name = stage.get("name") or "stage"
        stage_dir = Path(output_root) / run_id / stage_name
        node_dir = stage_dir / "node_library"
        output_path = stage_dir / "outward_graph.json"
        stage_driver_cfg = {**driver_cfg, **(stage.get("driver") or {})}
        stage_explore = stage.get("explore", {}) or {}
        stage_policy = stage.get("policy", {}) or {}
        stage_base_url = stage.get("base_url") or base_url
        seed_graph_path = Path(stage["seed_graph"]) if stage.get("seed_graph") else None
        if seed_graph_path and not stage_base_url:
            try:
                seed_graph = load_seed_graph(seed_graph_path)
                stage_base_url = seed_graph.get("root_url") or ""
            except Exception:
                stage_base_url = stage_base_url or ""
        explore_cfg = ExploreConfig(
            base_url=stage_base_url,
            max_depth=int(stage_explore.get("max_depth", 4)),
            max_nodes=int(stage_explore.get("max_nodes", 96)),
            per_page=int(stage_explore.get("per_page", 8)),
            dedup_mode=stage_explore.get("dedup_mode", "dom"),
            output=str(output_path),
            node_dir=str(node_dir),
            clean_output=False,
        )
        per_page = int(stage_explore.get("per_page", stage_explore.get("per_node", 8)))
        policy_cfg = PolicyConfig(
            name=stage_policy.get("name", "heuristic"),
            model=stage_policy.get("model", "gpt-4o-mini"),
            per_page=per_page,
            max_per_category=int(stage_policy.get("max_per_category", 2)),
        )
        driver = DriverConfig(
            mode=stage_driver_cfg.get("mode", "http"),
            storage_state=stage_driver_cfg.get("storage_state"),
            timeout_ms=int(stage_driver_cfg.get("timeout_ms", 30000)),
        ).build(base_url=stage_base_url, auth_dir=Path("auth"))
        policy = policy_cfg.build(prompt_manager=pm_shared)
        annotator = AnnotateConfig(
            enabled=bool(annotate_cfg.get("enabled", False)),
            prompts_dir=prompts_cfg.get("prompts_dir", "src/webtraverse/prompts/templates"),
            prompt_overrides=prompts_cfg.get("prompt_overrides"),
            prompt_site=prompts_cfg.get("prompt_site"),
            model=annotate_cfg.get("model"),
            fallback_model=stage_policy.get("model", "gpt-4o-mini"),
        ).build()

        if seed_graph_path:
            visit_counts = _load_visit_counts(seed_graph_path)
            seed_limit = int(stage.get("seed_limit", 0)) or int(stage_explore.get("seed_limit", 0)) or 32
            selector = stage.get("seed_selector", "frontier_diverse")
            seeds = _pick_seeds(seed_graph_path, selector, seed_limit, visit_counts)
            selection_meta = {
                "strategy": selector,
                "seed_limit": seed_limit,
                "seed_count": len(seeds),
                "seed_graph": str(seed_graph_path),
                "seeds": [s.__dict__ for s in seeds],
            }
            from .fine_grained import FineGrainedExplorer

            explorer = FineGrainedExplorer(
                driver=driver,
                policy=policy,
                max_depth=int(stage_explore.get("max_depth", 1)),
                max_nodes=int(stage_explore.get("max_nodes", 64)),
                per_node=int(stage_explore.get("per_node", 4)),
                node_output_dir=node_dir,
                prompt_log_path=stage_dir / "prompts.jsonl",
            )
            base_graph = ReplayGraph.from_dict(load_seed_graph(seed_graph_path))
            for node in base_graph.nodes.values():
                node.metadata.setdefault("origin", "base")
            graph = explorer.explore_from_seeds(stage_base_url, seeds, str(seed_graph_path), base_graph=base_graph)
            graph.save(output_path)
            _persist_stage_outputs(
                stage_dir=stage_dir,
                stage_name=stage_name,
                graph=graph,
                policy=policy,
                explorer=explorer,
                selection_meta=selection_meta,
                url_state_index=explorer.url_state_index,
            )
            _write_graph_html(output_path, stage_dir / "graph.html")
            explorer.close()
        else:
            explorer = ReplayTreeExplorer(
                driver=driver,
                policy=policy,
                dedup_mode=explore_cfg.dedup_mode,
                max_depth=explore_cfg.max_depth,
                max_nodes=explore_cfg.max_nodes,
                per_page=explore_cfg.per_page,
                node_output_dir=node_dir,
                annotator=annotator,
                require_ax_id=True,
            )
            graph = explorer.explore(base_url)
            graph.save(output_path)
            _persist_stage_outputs(
                stage_dir=stage_dir,
                stage_name=stage_name,
                graph=graph,
                policy=policy,
                explorer=explorer,
            )
            _write_graph_html(output_path, stage_dir / "graph.html")
            if hasattr(explorer, "close"):
                explorer.close()
