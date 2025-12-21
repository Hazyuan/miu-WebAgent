from __future__ import annotations

import json
import logging
import copy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from ..core.config import AnnotateConfig, DriverConfig, ExploreConfig, PolicyConfig
from ..core import ReplayGraph, Deduper
from .explorer import ReplayTreeExplorer
from ..prompts import PromptManager
from .fine_grained import SeedNode, load_seed_graph, select_frontier_diverse, select_all_diverse, FineGrainedExplorer
from .task_synthesis import TaskSynthesisRunner
from ..scripts.visualize_graph import HTML_TEMPLATE, build_payload, load_graph

logger = logging.getLogger(__name__)


def _default_run_id(base_url: str) -> str:
    parsed = urlparse(base_url)
    host = parsed.netloc or parsed.path.split("/")[0]
    slug = host.replace(":", "_").replace("/", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{stamp}"


def _resolve_action_format(stage_cfg: Dict[str, Any], driver_mode: str, run_cfg: Optional[Dict[str, Any]] = None) -> str:
    """
    Decide action template format for a stage.
    - Explicit stage.action_format wins.
    - Then global run.action_format (if provided).
    - Fallback: browsergym for browsergym driver, axtree otherwise.
    """
    fmt = (stage_cfg.get("action_format") or (run_cfg or {}).get("action_format") or "").lower()
    if fmt in {"browsergym", "webarena"}:
        return "browsergym"
    if fmt in {"axtree", "ax"}:
        return "axtree"
    if driver_mode == "browsergym":
        return "browsergym"
    if driver_mode in {"scriptenv", "playwright"}:
        return "axtree"
    return "browsergym"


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


def _select_stage(
    config: Dict[str, Any],
    predicate,
    missing_message: str,
) -> Dict[str, Any]:
    """
    Build a new config that contains exactly one stage matching the predicate.
    """
    run_cfg = config.get("run") or {}
    stages = run_cfg.get("stages") or []
    chosen = None
    for stage in stages:
        if predicate(stage):
            chosen = stage
            break
    if chosen is None:
        raise ValueError(missing_message)
    new_run_cfg = copy.deepcopy(run_cfg)
    new_run_cfg["stages"] = [copy.deepcopy(chosen)]
    return {"run": new_run_cfg}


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
    return _pick_seeds_from_lists(nodes, edges, selector, limit, visit_counts)


def _pick_seeds_from_lists(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], selector: str, limit: int, visit_counts: Dict[str, int]) -> List[SeedNode]:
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


def _graph_to_seed_payload(graph: ReplayGraph, max_depth: Optional[int] = None) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    for n in graph.nodes.values():
        if max_depth is not None and n.depth >= max_depth:
            continue
        nodes.append(
            {
                "node_id": n.node_id,
                "url": n.url,
                "storage_state": n.storage_state,
                "trace": list(n.trace),
                "depth": n.depth,
            }
        )
    return {"nodes": nodes, "edges": list(graph.edges)}


def run_staged(config: Dict[str, Any]) -> None:
    run_cfg = config.get("run") or {}
    stages = run_cfg.get("stages") or []
    if not stages:
        raise ValueError("No stages provided in config.")
    base_url = run_cfg.get("base_url") or ""
    output_root = run_cfg.get("output_root") or "outputs"
    run_id = run_cfg.get("run_id") or _default_run_id(base_url)
    run_root = Path(output_root) / run_id
    driver_cfg = run_cfg.get("driver") or {}
    annotate_cfg = run_cfg.get("annotate") or {}
    prompts_cfg = run_cfg.get("prompts") or {}
    pm_shared = _build_prompt_manager(prompts_cfg)
    task_stages = [s for s in stages if (s.get("kind") or "").lower() == "task_synthesis"]
    explore_stages = [s for s in stages if (s.get("kind") or "").lower() != "task_synthesis"]

    last_graph_path: Optional[Path] = None
    last_node_dir: Optional[Path] = None

    for stage in explore_stages:
        stage_name = stage.get("name") or "stage"
        stage_dir = Path(output_root) / run_id / stage_name
        node_dir = stage_dir / "node_library"
        output_path = stage_dir / "outward_graph.json"
        stage_driver_cfg = {**driver_cfg, **(stage.get("driver") or {})}
        stage_explore = stage.get("explore", {}) or {}
        stage_policy = stage.get("policy", {}) or {}
        stage_base_url = stage.get("base_url") or base_url
        seed_graph_path = Path(stage["seed_graph"]) if stage.get("seed_graph") else None
        stage_action_format = _resolve_action_format(stage, stage_driver_cfg.get("mode", driver_cfg.get("mode", "")), run_cfg)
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
            concurrency=int(stage_explore.get("concurrency", 1)),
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
        driver_conf = DriverConfig(
            mode=stage_driver_cfg.get("mode", "http"),
            storage_state=stage_driver_cfg.get("storage_state"),
            timeout_ms=int(stage_driver_cfg.get("timeout_ms", 30000)),
        )
        driver = driver_conf.build(base_url=stage_base_url, auth_dir=Path("auth"))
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
                concurrency=int(stage_explore.get("concurrency", 1)),
                driver_factory=lambda: driver_conf.build(base_url=stage_base_url, auth_dir=Path("auth")),
                action_format=stage_action_format,
            )
            base_graph = ReplayGraph.from_dict(load_seed_graph(seed_graph_path))
            for node in base_graph.nodes.values():
                node.metadata.setdefault("origin", "base")
            graph = explorer.explore_from_seeds(stage_base_url, seeds, str(seed_graph_path), base_graph=base_graph)
            graph.save(output_path)
            last_graph_path = output_path
            last_node_dir = node_dir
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
                concurrency=explore_cfg.concurrency,
                driver_factory=lambda: driver_conf.build(base_url=stage_base_url, auth_dir=Path("auth")),
                action_format=stage_action_format,
            )
            graph = explorer.explore(base_url)
            graph.save(output_path)
            last_graph_path = output_path
            last_node_dir = node_dir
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

    for stage in task_stages:
        stage_graph = (
            stage.get("seed_graph")
            or (str(last_graph_path) if last_graph_path else None)
            or run_cfg.get("seed_graph")
            or str(run_root / "outward_graph.json")
        )
        graph_path = Path(stage_graph)
        node_dir = Path(stage.get("node_dir") or (last_node_dir if last_node_dir is not None else graph_path.parent / "node_library"))
        if not graph_path.exists():
            logger.warning("Task synthesis stage %s skipped: graph %s not found.", stage.get("name") or "", graph_path)
            continue
        TaskSynthesisRunner(
            stage_cfg=stage,
            run_root=run_root,
            pm_shared=pm_shared,
            graph_path=graph_path,
            node_dir=node_dir,
        ).run()


def run_iterative(config: Dict[str, Any]) -> None:
    """
    Iterate base (ReplayTreeExplorer) and fine-grained (FineGrainedExplorer) stages
    until reaching max_total_nodes or hitting iteration count.
    """
    run_cfg = config.get("run") or {}
    stages = run_cfg.get("stages") or []
    task_stages = [s for s in stages if (s.get("kind") or "").lower() == "task_synthesis"]
    explore_stages = [s for s in stages if (s.get("kind") or "").lower() != "task_synthesis"]
    base_stage = None
    fine_stage = None
    if len(explore_stages) >= 1:
        for stage in explore_stages:
            if not stage.get("seed_graph") and base_stage is None:
                base_stage = stage
            elif fine_stage is None:
                fine_stage = stage
        if base_stage is None or fine_stage is None:
            raise ValueError("Iterative run expects one base stage (no seed_graph) and one fine-grained stage (second stage).")
    else:
        if not task_stages:
            raise ValueError("Iterative run requires at least one stage.")

    base_url = run_cfg.get("base_url") or ""
    output_root = run_cfg.get("output_root") or "outputs"
    run_id = run_cfg.get("run_id") or _default_run_id(base_url)
    run_root = Path(output_root) / run_id
    node_dir = run_root / "node_library"

    if not explore_stages and task_stages:
        graph_path = Path(run_cfg.get("seed_graph") or run_root / "outward_graph.json")
        if not graph_path.exists():
            logger.warning("No exploration stages and graph %s missing; task_synthesis skipped.", graph_path)
            return
        for stage in task_stages:
            stage_graph = Path(stage.get("seed_graph") or graph_path)
            stage_node_dir = Path(stage.get("node_dir") or node_dir)
            if not stage_graph.exists():
                logger.warning("Task synthesis stage %s skipped: graph %s not found.", stage.get("name") or "", stage_graph)
                continue
            TaskSynthesisRunner(
                stage_cfg=stage,
                run_root=run_root,
                pm_shared=_build_prompt_manager(run_cfg.get("prompts") or {}),
                graph_path=stage_graph,
                node_dir=stage_node_dir,
            ).run()
        return

    stages = explore_stages
    base_stage_url = base_stage.get("base_url") or base_url
    fine_stage_url = fine_stage.get("base_url") or base_url
    iterations = int(run_cfg.get("iterations", 1))
    max_total_nodes = int(run_cfg.get("max_total_nodes", 0))
    driver_cfg = run_cfg.get("driver") or {}
    annotate_cfg = run_cfg.get("annotate") or {}
    prompts_cfg = run_cfg.get("prompts") or {}
    pm_shared = _build_prompt_manager(prompts_cfg)

    base_explore_cfg = base_stage.get("explore", {}) or {}
    base_policy_cfg = base_stage.get("policy", {}) or {}
    base_driver_cfg = {**driver_cfg, **(base_stage.get("driver") or {})}
    base_action_format = _resolve_action_format(base_stage, base_driver_cfg.get("mode", ""), run_cfg)
    base_explore = ExploreConfig(
        base_url=base_stage_url,
        max_depth=int(base_explore_cfg.get("max_depth", 2)),
        max_nodes=int(base_explore_cfg.get("max_nodes", 64)),
        per_page=int(base_explore_cfg.get("per_page", 6)),
        dedup_mode=base_explore_cfg.get("dedup_mode", "dom"),
        concurrency=int(base_explore_cfg.get("concurrency", 1)),
        output=str(run_root / "outward_graph.json"),
        node_dir=str(node_dir),
        clean_output=False,
    )
    base_policy = PolicyConfig(
        name=base_policy_cfg.get("name", "category-llm"),
        model=base_policy_cfg.get("model", "gpt-4o-mini"),
        per_page=base_explore.per_page,
        max_per_category=int(base_policy_cfg.get("max_per_category", 2)),
    ).build(prompt_manager=pm_shared)
    base_driver_conf = DriverConfig(
        mode=base_driver_cfg.get("mode", "http"),
        storage_state=base_driver_cfg.get("storage_state"),
        timeout_ms=int(base_driver_cfg.get("timeout_ms", 30000)),
    )
    annotator = AnnotateConfig(
        enabled=bool(annotate_cfg.get("enabled", False)),
        prompts_dir=prompts_cfg.get("prompts_dir", "src/webtraverse/prompts/templates"),
        prompt_overrides=prompts_cfg.get("prompt_overrides"),
        prompt_site=prompts_cfg.get("prompt_site"),
        model=annotate_cfg.get("model"),
        fallback_model=base_policy_cfg.get("model", "gpt-4o-mini"),
    ).build()

    fine_explore_cfg = fine_stage.get("explore", {}) or {}
    fine_policy_cfg = fine_stage.get("policy", {}) or {}
    fine_driver_cfg = {**driver_cfg, **(fine_stage.get("driver") or {})}
    fine_action_format = _resolve_action_format(fine_stage, fine_driver_cfg.get("mode", ""), run_cfg)
    fine_policy = PolicyConfig(
        name=fine_policy_cfg.get("name", "llm_action"),
        model=fine_policy_cfg.get("model", "gpt-4o-mini"),
        per_page=int(fine_explore_cfg.get("per_node", fine_explore_cfg.get("per_page", 4))),
        max_per_category=int(fine_policy_cfg.get("max_per_category", 2)),
    ).build(prompt_manager=pm_shared)
    fine_driver_conf = DriverConfig(
        mode=fine_driver_cfg.get("mode", "http"),
        storage_state=fine_driver_cfg.get("storage_state"),
        timeout_ms=int(fine_driver_cfg.get("timeout_ms", 30000)),
    )

    base_deduper = Deduper(dedup_mode=base_explore.dedup_mode)
    fine_deduper = Deduper(dedup_mode=fine_explore_cfg.get("dedup_mode", "axtree"))
    graph: Optional[ReplayGraph] = None
    start_graph_path = run_cfg.get("seed_graph") or fine_stage.get("seed_graph") or base_stage.get("seed_graph")
    if start_graph_path:
        try:
            graph = ReplayGraph.from_dict(load_seed_graph(Path(start_graph_path)))
            logger.info("Loaded starting graph from %s", start_graph_path)
        except Exception as exc:
            logger.warning("Failed to load starting graph %s: %s", start_graph_path, exc)

    visit_counts: Dict[str, int] = {}

    for i in range(iterations):
        current_nodes = len(graph.nodes) if graph else 0
        if max_total_nodes and current_nodes >= max_total_nodes:
            logger.info("Reached max_total_nodes=%d; stopping iterations.", max_total_nodes)
            break

        iter_dir = run_root / f"iter_{i + 1}"

        # --- Base stage ---
        base_stage_dir = iter_dir / (base_stage.get("name") or "base")
        base_stage_dir.mkdir(parents=True, exist_ok=True)
        base_output_path = base_stage_dir / "outward_graph.json"
        base_limit = current_nodes + base_explore.max_nodes
        if max_total_nodes:
            base_limit = min(base_limit, max_total_nodes)
        driver = base_driver_conf.build(base_url=base_stage_url, auth_dir=Path("auth"))
        base_explorer = ReplayTreeExplorer(
            driver=driver,
            policy=base_policy,
            deduper=base_deduper,
            dedup_mode=base_explore.dedup_mode,
            max_depth=base_explore.max_depth,
            max_nodes=base_limit,
            per_page=base_explore.per_page,
            node_output_dir=node_dir,
            annotator=annotator,
            require_ax_id=True,
            concurrency=base_explore.concurrency,
            driver_factory=lambda: base_driver_conf.build(base_url=base_stage_url, auth_dir=Path("auth")),
            phase="base",
            action_format=base_action_format,
        )
        if graph is None:
            graph = base_explorer.explore(base_stage_url)
        else:
            payload = _graph_to_seed_payload(graph, max_depth=base_explore.max_depth)
            seed_limit = int(base_stage.get("seed_limit", base_explore.per_page * 2))
            selector = base_stage.get("seed_selector", "frontier_diverse")
            seeds = _pick_seeds_from_lists(payload["nodes"], payload["edges"], selector, seed_limit, visit_counts)
            frontier_ids = [s.source_node_id for s in seeds if s.source_node_id in graph.nodes]
            if not frontier_ids:
                frontier_ids = [n.node_id for n in graph.nodes.values() if n.depth < base_explore.max_depth]
            graph = base_explorer.explore_from_frontier(base_stage_url, graph, frontier_ids)
        graph.save(base_output_path)
        _persist_stage_outputs(
            stage_dir=base_stage_dir,
            stage_name=base_stage.get("name", "base"),
            graph=graph,
            policy=base_policy,
            explorer=base_explorer,
        )
        _write_graph_html(base_output_path, base_stage_dir / "graph.html")
        visit_counts.update(base_explorer.visit_counts)
        if hasattr(base_explorer, "close"):
            base_explorer.close()
        if max_total_nodes and len(graph.nodes) >= max_total_nodes:
            logger.info("Reached max_total_nodes after base stage in iter %d", i + 1)
            break

        # --- Fine-grained stage ---
        fine_stage_dir = iter_dir / (fine_stage.get("name") or "fine_grained")
        fine_stage_dir.mkdir(parents=True, exist_ok=True)
        fine_output_path = fine_stage_dir / "outward_graph.json"
        fine_limit = len(graph.nodes) + int(fine_explore_cfg.get("max_nodes", 64))
        if max_total_nodes:
            fine_limit = min(fine_limit, max_total_nodes)
        fine_driver = fine_driver_conf.build(base_url=fine_stage_url, auth_dir=Path("auth"))
        fine_explorer = FineGrainedExplorer(
            driver=fine_driver,
            policy=fine_policy,
            deduper=fine_deduper,
            max_depth=int(fine_explore_cfg.get("max_depth", 1)),
            max_nodes=fine_limit,
            per_node=int(fine_explore_cfg.get("per_node", fine_explore_cfg.get("per_page", 4))),
            node_output_dir=node_dir,
            prompt_log_path=fine_stage_dir / "prompts.jsonl",
            concurrency=int(fine_explore_cfg.get("concurrency", 1)),
            driver_factory=lambda: fine_driver_conf.build(base_url=fine_stage_url, auth_dir=Path("auth")),
            action_format=fine_action_format,
        )
        fine_seed_limit = int(fine_stage.get("seed_limit", fine_explore_cfg.get("seed_limit", 32)))
        fine_selector = fine_stage.get("seed_selector", "frontier_diverse")
        payload = _graph_to_seed_payload(graph, max_depth=None)
        seeds = _pick_seeds_from_lists(payload["nodes"], payload["edges"], fine_selector, fine_seed_limit, visit_counts)
        graph = fine_explorer.explore_from_seeds(fine_stage_url, seeds, str(base_output_path), base_graph=graph)
        graph.save(fine_output_path)
        _persist_stage_outputs(
            stage_dir=fine_stage_dir,
            stage_name=fine_stage.get("name", "fine_grained"),
            graph=graph,
            policy=fine_policy,
            explorer=fine_explorer,
            selection_meta={
                "strategy": fine_selector,
                "seed_limit": fine_seed_limit,
                "seed_count": len(seeds),
            },
            url_state_index=fine_explorer.url_state_index,
        )
        visit_counts.update(fine_explorer.visit_counts)
        _write_graph_html(fine_output_path, fine_stage_dir / "graph.html")
        if hasattr(fine_explorer, "close"):
            fine_explorer.close()
        if max_total_nodes and len(graph.nodes) >= max_total_nodes:
            logger.info("Reached max_total_nodes=%d; stopping at end of iter %d", max_total_nodes, i + 1)
            break
    if graph:
        final_path = run_root / "outward_graph.json"
        graph.save(final_path)
        _write_graph_html(final_path, run_root / "graph.html")
        for stage in task_stages:
            graph_path = Path(stage.get("seed_graph") or final_path)
            stage_node_dir = Path(stage.get("node_dir") or node_dir)
            if not graph_path.exists():
                logger.warning("Task synthesis stage %s skipped: graph %s not found.", stage.get("name") or "", graph_path)
                continue
            TaskSynthesisRunner(
                stage_cfg=stage,
                run_root=run_root,
                pm_shared=pm_shared,
                graph_path=graph_path,
                node_dir=stage_node_dir,
            ).run()


def run_base_stage(config: Dict[str, Any]) -> None:
    """
    Execute only the base (non-seed) stage described in the config.
    """
    filtered = _select_stage(
        config,
        predicate=lambda s: not s.get("seed_graph"),
        missing_message="No base stage found (expected a stage without seed_graph).",
    )
    run_staged(filtered)


def run_fine_grained_stage(config: Dict[str, Any]) -> None:
    """
    Execute only the fine-grained stage (requires seed_graph) described in the config.
    """
    filtered = _select_stage(
        config,
        predicate=lambda s: bool(s.get("seed_graph")),
        missing_message="No fine-grained stage found (expected a stage with seed_graph).",
    )
    run_staged(filtered)
