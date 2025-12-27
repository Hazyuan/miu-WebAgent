from __future__ import annotations

import json
import logging
import copy
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from ..core.config import AnnotateConfig, DriverConfig, ExploreConfig, PolicyConfig
from ..core import ReplayGraph, Deduper
from ..core.dedup_policy import resolve_fingerprint
from .explorer import ReplayTreeExplorer
from ..prompts import PromptManager
from .fine_grained import SeedNode, load_seed_graph, select_frontier_diverse, select_all_diverse, FineGrainedExplorer
from .output import persist_stage_outputs, write_graph_html
from .driver_manager import DriverManager
from .task_synthesis import TaskSynthesisRunner
from ..llm.usage import collect_usage

logger = logging.getLogger(__name__)


def _default_run_id(base_url: str, prefix: str = "") -> str:
    parsed = urlparse(base_url)
    host = parsed.netloc or parsed.path.split("/")[0]
    slug = host.replace(":", "_").replace("/", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if prefix:
        return f"{prefix}_{stamp}"
    return f"{slug}_{stamp}"


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as exc:  # pragma: no cover - import error
        raise RuntimeError("PyYAML is required for --config usage.") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _expand_env(obj: Any) -> Any:
    """
    Recursively expand environment variables in strings inside mappings/lists.
    """
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    if isinstance(obj, list):
        return [_expand_env(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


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
    cfg = _expand_env(_load_yaml(path))
    for item in overrides or []:
        if "=" not in item:
            continue
        key, raw_val = item.split("=", 1)
        _set_by_path(cfg, key.strip(), _coerce_value(raw_val.strip()))
    return _expand_env(cfg)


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


def _pick_seeds_from_lists(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], selector: str, limit: int, visit_counts: Dict[str, int], iteration: Optional[int] = None) -> List[SeedNode]:
    if selector == "frontier_diverse":
        return select_frontier_diverse(nodes, edges, limit, visit_counts)
    if selector == "all_diverse":
        return select_all_diverse(nodes, limit, visit_counts)
    if selector == "frontier":
        return select_frontier_diverse(nodes, edges, limit, visit_counts)
    if selector in {"fine_new_all", "fine_grained_all"}:
        fine_nodes = [
            n
            for n in nodes
            if n.get("metadata", {}).get("origin") == "fine_grained"
            and (iteration is None or n.get("metadata", {}).get("iteration") == iteration)
        ]
        fine_nodes.sort(key=lambda n: int(n.get("node_id", -1)))
        return [
            SeedNode(
                source_node_id=int(n.get("node_id", -1)),
                url=n.get("url", ""),
                storage_state=n.get("storage_state"),
                trace=list(n.get("trace") or []),
                depth=int(n.get("depth", 0)),
            )
            for n in fine_nodes
        ]
    if selector in {"prev_new", "new_iteration"} and iteration is not None:
        recent = [n for n in nodes if n.get("metadata", {}).get("iteration") == iteration]
        seeds = [
            SeedNode(
                source_node_id=int(n.get("node_id", -1)),
                url=n.get("url", ""),
                storage_state=n.get("storage_state"),
                trace=list(n.get("trace") or []),
                depth=int(n.get("depth", 0)),
            )
            for n in recent[:limit]
        ]
        if seeds:
            return seeds
    if selector in {"prev_base_new", "prev_base"} and iteration is not None:
        target_iter = iteration - 1
        if target_iter >= 1:
            recent = [
                n
                for n in nodes
                if n.get("metadata", {}).get("origin") == "base"
                and n.get("metadata", {}).get("iteration") == target_iter
            ]
            seeds = [
                SeedNode(
                    source_node_id=int(n.get("node_id", -1)),
                    url=n.get("url", ""),
                    storage_state=n.get("storage_state"),
                    trace=list(n.get("trace") or []),
                    depth=int(n.get("depth", 0)),
                )
                for n in recent[:limit]
            ]
            if seeds:
                return seeds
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
                "metadata": n.metadata,
            }
        )
    return {"nodes": nodes, "edges": list(graph.edges)}


class StageRunner:
    """
    Unified stage runner to build components, execute a stage, and persist outputs.
    Supports base (ReplayTreeExplorer) and fine-grained (seeded) stages.
    """

    def __init__(self, stage: Dict[str, Any], run_cfg: Dict[str, Any], pm_shared: Optional[PromptManager]):
        self.stage = stage
        self.run_cfg = run_cfg
        self.pm_shared = pm_shared

    def run(self) -> ReplayGraph:
        cfg = {"run": copy.deepcopy(self.run_cfg)}
        cfg["run"]["stages"] = [copy.deepcopy(self.stage)]
        cfg["run"]["mode"] = "iterative"
        cfg["run"]["iterations"] = 1
        runner = IterativeRunner(cfg, pm_shared=self.pm_shared)
        runner.run()
        run_root = Path(cfg["run"].get("output_root") or "outputs") / (cfg["run"].get("run_id") or "")
        graph_path = run_root / "outward_graph.json"
        if graph_path.exists():
            return ReplayGraph.from_dict(load_seed_graph(graph_path))
        return ReplayGraph(root_url=cfg["run"].get("base_url", ""))

class IterativeRunner:
    """
    Iterative runner that orchestrates base + fine-grained stages for multiple loops,
    reusing the same graph and unified output writer/driver pool.
    """

    def __init__(self, config: Dict[str, Any], pm_shared: Optional[PromptManager] = None):
        self.config = config
        self.run_cfg = config.get("run") or {}
        self.pm_shared = pm_shared

    def run(self) -> None:
        run_cfg = self.run_cfg
        stages = run_cfg.get("stages") or []
        task_stages = [s for s in stages if (s.get("kind") or "").lower() == "task_synthesis"]
        explore_stages = [s for s in stages if (s.get("kind") or "").lower() != "task_synthesis"]
        if not stages:
            raise ValueError("Iterative run requires at least one stage.")
        if not explore_stages and task_stages:
            run_root = Path(run_cfg.get("output_root") or "outputs") / (run_cfg.get("run_id") or _default_run_id(""))
            seed_run_id = run_cfg.get("seed_run_id") or ""
            seed_root = (Path(run_cfg.get("output_root") or "outputs") / seed_run_id) if seed_run_id else run_root
            graph_path = Path(run_cfg.get("seed_graph") or seed_root / "outward_graph.json")
            if not graph_path.exists():
                logger.warning("No exploration stages and graph %s missing; task_synthesis skipped.", graph_path)
                return
            node_dir = Path(run_cfg.get("seed_node_dir") or seed_root / "node_library")
            if not node_dir.exists():
                near = graph_path.parent / "node_library"
                if near.exists():
                    node_dir = near
                else:
                    near = graph_path.parent.parent / "node_library"
                    if near.exists():
                        node_dir = near
            for stage in task_stages:
                TaskSynthesisRunner(stage_cfg=stage, run_root=run_root, pm_shared=self.pm_shared, graph_path=graph_path, node_dir=node_dir).run()
            return

        stages = explore_stages
        base_stage = None
        fine_stage = None
        respect_order = bool(run_cfg.get("respect_stage_order", False))
        if respect_order and len(stages) >= 1:
            # If respecting order, map by name/kind hints so first stage can be fine_grained.
            def _is_fine(stage: Dict[str, Any]) -> bool:
                name = (stage.get("name") or "").lower()
                kind = (stage.get("kind") or "").lower()
                return "fine" in name or "fine" in kind

            if _is_fine(stages[0]):
                fine_stage = stages[0]
                base_stage = stages[1] if len(stages) > 1 else None
            else:
                base_stage = stages[0]
                fine_stage = stages[1] if len(stages) > 1 else None
        elif len(stages) == 1:
            base_stage = stages[0]
        else:
            for stage in stages:
                if base_stage is None and not stage.get("seed_graph"):
                    base_stage = stage
                    continue
                if fine_stage is None:
                    fine_stage = stage
            if base_stage is None:
                base_stage = stages[0]
            if fine_stage is None and len(stages) > 1:
                fine_stage = stages[1]

        base_url = run_cfg.get("base_url") or ""
        base_stage_url = base_stage.get("base_url") or base_url
        # Fine stage should fall back to the main base_url when not explicitly set
        fine_stage_url = (fine_stage.get("base_url") or base_url) if fine_stage else base_url
        fine_first = False
        if respect_order and stages:
            first = stages[0]
            name0 = (first.get("name") or "").lower()
            kind0 = (first.get("kind") or "").lower()
            fine_first = ("fine" in name0) or ("fine" in kind0)
        output_root = run_cfg.get("output_root") or "outputs"
        run_id = run_cfg.get("run_id") or _default_run_id(base_url, run_cfg.get("run_id_prefix", ""))
        run_root = Path(output_root) / run_id
        run_root.mkdir(parents=True, exist_ok=True)
        node_dir = run_root / "node_library"
        iterations = int(run_cfg.get("iterations", 1))
        max_total_nodes = int(run_cfg.get("max_total_nodes", 0))
        driver_cfg = run_cfg.get("driver") or {}
        annotate_cfg = run_cfg.get("annotate") or {}
        prompts_cfg = run_cfg.get("prompts") or {}

        base_explore_cfg = base_stage.get("explore", {}) or {}
        base_policy_cfg = base_stage.get("policy", {}) or {}
        base_driver_cfg = {**driver_cfg, **(base_stage.get("driver") or {})}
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
        base_policy_name = base_policy_cfg.get("name")
        if not base_policy_name:
            base_policy_name = "llm_action"
        base_policy = PolicyConfig(
            name=base_policy_name,
            model=base_policy_cfg.get("model", "gpt-4o-mini"),
            per_page=base_explore.per_page,
            max_per_category=int(base_policy_cfg.get("max_per_category", 2)),
            category_input=base_policy_cfg.get("category_input", "axtree+actions"),
        ).build(prompt_manager=self.pm_shared)
        base_driver_conf = DriverConfig(
            mode=base_driver_cfg.get("mode", "scriptenv"),
            storage_state=base_driver_cfg.get("storage_state"),
            timeout_ms=int(base_driver_cfg.get("timeout_ms", 30000)),
            current_viewport_only=bool(base_driver_cfg.get("current_viewport_only", False)),
            include_url_in_axtree=bool(base_driver_cfg.get("include_url_in_axtree", False)),
        )
        base_driver_factory = lambda: base_driver_conf.build(base_url=base_stage_url, auth_dir=Path("auth"))
        base_driver_manager = None
        base_pool_size = int(base_driver_cfg.get("pool_size", base_explore.concurrency))
        if base_explore.concurrency > 1:
            base_driver_manager = DriverManager(
                base_driver_factory,
                pool_size=base_pool_size,
                warmup=bool(base_driver_cfg.get("warmup_pool", False)),
            )
        base_fp_fn = resolve_fingerprint(base_explore.dedup_mode)
        annotator = AnnotateConfig(
            enabled=bool(annotate_cfg.get("enabled", False)),
            prompts_dir=prompts_cfg.get("prompts_dir", "src/webtraverse/prompts/templates"),
            prompt_overrides=prompts_cfg.get("prompt_overrides"),
            prompt_site=prompts_cfg.get("prompt_site"),
            model=annotate_cfg.get("model"),
            fallback_model=base_policy_cfg.get("model", "gpt-4o-mini"),
            qa_enabled=bool(annotate_cfg.get("qa_enabled", False)),
            page_tasks_enabled=bool(annotate_cfg.get("page_tasks_enabled", True)),
            action_semantic_enabled=bool(annotate_cfg.get("action_semantic_enabled", True)),
        ).build()

        fine_explore_cfg = fine_stage.get("explore", {}) if fine_stage else {}
        fine_policy_cfg = fine_stage.get("policy", {}) if fine_stage else {}
        fine_driver_cfg = {**driver_cfg, **(fine_stage.get("driver") or {})} if fine_stage else {}
        fine_policy = None
        fine_driver_conf = None
        fine_driver_factory = None
        fine_driver_manager = None
        fine_fp_fn = None
        if fine_stage:
            fine_policy = PolicyConfig(
                name=fine_policy_cfg.get("name", "llm_action"),
                model=fine_policy_cfg.get("model", "gpt-4o-mini"),
                per_page=int(fine_explore_cfg.get("per_node", fine_explore_cfg.get("per_page", 4))),
                max_per_category=int(fine_policy_cfg.get("max_per_category", 2)),
                category_input=fine_policy_cfg.get("category_input", "axtree+actions"),
            ).build(prompt_manager=self.pm_shared)
            fine_driver_conf = DriverConfig(
                mode=fine_driver_cfg.get("mode", "scriptenv"),
                storage_state=fine_driver_cfg.get("storage_state"),
                timeout_ms=int(fine_driver_cfg.get("timeout_ms", 30000)),
                current_viewport_only=bool(fine_driver_cfg.get("current_viewport_only", False)),
                include_url_in_axtree=bool(fine_driver_cfg.get("include_url_in_axtree", False)),
            )
            fine_driver_factory = lambda: fine_driver_conf.build(base_url=fine_stage_url, auth_dir=Path("auth"))
            fine_pool_size = int(fine_driver_cfg.get("pool_size", fine_explore_cfg.get("concurrency", 1)))
            if int(fine_explore_cfg.get("concurrency", 1)) > 1:
                fine_driver_manager = DriverManager(
                    fine_driver_factory,
                    pool_size=fine_pool_size,
                    warmup=bool(fine_driver_cfg.get("warmup_pool", False)),
                )
            fine_fp_fn = resolve_fingerprint(fine_explore_cfg.get("dedup_mode", "axtree"))
        fine_stay_on_page = bool(fine_explore_cfg.get("stay_on_page", False))

        base_deduper = Deduper(dedup_mode=base_explore.dedup_mode)
        fine_deduper = Deduper(dedup_mode=fine_explore_cfg.get("dedup_mode", "axtree")) if fine_stage else None
        graph: Optional[ReplayGraph] = None
        start_graph_path = (
            run_cfg.get("seed_graph")
            or (fine_stage.get("seed_graph") if fine_stage else None)
            or base_stage.get("seed_graph")
        )
        expected_node_dir = None
        if start_graph_path:
            candidate = Path(start_graph_path).parent / "node_library"
            if candidate.exists():
                expected_node_dir = candidate
        if start_graph_path:
            try:
                graph = ReplayGraph.from_dict(load_seed_graph(Path(start_graph_path)))
                logger.info("Loaded starting graph from %s", start_graph_path)
            except Exception as exc:
                logger.warning("Failed to load starting graph %s: %s", start_graph_path, exc)

        visit_counts: Dict[str, int] = {}

        for i in range(iterations):
            iter_idx = i + 1
            current_nodes = len(graph.nodes) if graph else 0
            if max_total_nodes and current_nodes >= max_total_nodes:
                logger.info("Reached max_total_nodes=%d; stopping iterations.", max_total_nodes)
                break

            iter_dir = run_root / f"iter_{i + 1}"

            base_stage_dir = iter_dir / (base_stage.get("name") or "base")
            base_stage_dir.mkdir(parents=True, exist_ok=True)
            base_output_path = base_stage_dir / "outward_graph.json"
            fine_stage_dir = None
            fine_output_path = None
            if fine_stage:
                fine_stage_dir = iter_dir / (fine_stage.get("name") or "fine_grained")
                fine_stage_dir.mkdir(parents=True, exist_ok=True)
                fine_output_path = fine_stage_dir / "outward_graph.json"

            def _attach_stage_log(stage_dir: Path) -> Optional[logging.Handler]:
                try:
                    log_path = stage_dir / "run.log"
                    handler = logging.FileHandler(log_path, encoding="utf-8")
                    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
                    logging.getLogger().addHandler(handler)
                    logging.getLogger(__name__).info("Stage log file: %s", log_path)
                    return handler
                except Exception as exc:
                    logger.warning("Failed to attach stage log file: %s", exc)
                    return None

            def _detach_stage_log(handler: Optional[logging.Handler]) -> None:
                if handler is None:
                    return
                try:
                    logging.getLogger().removeHandler(handler)
                    handler.close()
                except Exception:
                    pass

            def _run_base_stage() -> bool:
                nonlocal graph, visit_counts
                base_limit = (len(graph.nodes) if graph else 0) + base_explore.max_nodes
                if max_total_nodes:
                    base_limit = min(base_limit, max_total_nodes)
                pre_base_ids = set(graph.nodes.keys()) if graph else set()
                base_log_handler = _attach_stage_log(base_stage_dir)
                driver = base_driver_conf.build(base_url=base_stage_url, auth_dir=Path("auth"))
                if base_driver_manager:
                    base_driver_manager.register(driver)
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
                    driver_factory=base_driver_factory,
                    driver_manager=base_driver_manager,
                    phase="base",
                    fingerprint_fn=base_fp_fn,
                    stay_on_page=False,
                    expected_node_dir=expected_node_dir,
                )
                try:
                    if graph is None:
                        graph = base_explorer.explore(base_stage_url)
                    else:
                        payload = _graph_to_seed_payload(graph, max_depth=base_explore.max_depth)
                        seed_limit = int(base_stage.get("seed_limit", base_explore.per_page * 2))
                        selector = base_stage.get("seed_selector", "frontier_diverse")
                        seeds = _pick_seeds_from_lists(payload["nodes"], payload["edges"], selector, seed_limit, visit_counts, iteration=iter_idx)
                        frontier_ids = [s.source_node_id for s in seeds if s.source_node_id in graph.nodes]
                        if not frontier_ids:
                            frontier_ids = [n.node_id for n in graph.nodes.values() if n.depth < base_explore.max_depth]
                        graph = base_explorer.explore_from_frontier(base_stage_url, graph, frontier_ids)
                finally:
                    _detach_stage_log(base_log_handler)
                new_base_ids = set(graph.nodes.keys()) - pre_base_ids
                for nid in new_base_ids:
                    node = graph.nodes.get(nid)
                    if node is None:
                        continue
                    node.metadata.setdefault("origin", "base")
                    node.metadata["iteration"] = iter_idx
                graph.save(base_output_path)
                try:
                    summary = collect_usage(getattr(base_policy, "model", ""), [base_policy])
                    (base_stage_dir / "usage.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
                    logger.info(
                        "LLM usage (base_policy): model=%s calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                        getattr(base_policy, "model", ""),
                        summary.call_count,
                        summary.prompt_tokens,
                        summary.completion_tokens,
                        summary.estimated_cost,
                    )
                except Exception:
                    pass
                persist_stage_outputs(
                    stage_dir=base_stage_dir,
                    stage_name=base_stage.get("name", "base"),
                    graph=graph,
                    policy=base_policy,
                    explorer=base_explorer,
                    annotator=annotator,
                )
                write_graph_html(base_output_path, base_stage_dir / "graph.html")
                visit_counts.update(base_explorer.visit_counts)
                if hasattr(base_explorer, "close"):
                    base_explorer.close()
                if max_total_nodes and len(graph.nodes) >= max_total_nodes:
                    logger.info("Reached max_total_nodes after base stage in iter %d", i + 1)
                    return True
                return False

            def _run_fine_stage() -> bool:
                nonlocal graph, visit_counts
                if not fine_stage:
                    return False
                fine_seed_limit = int(fine_stage.get("seed_limit", fine_explore_cfg.get("seed_limit", 32)))
                fine_selector = fine_stage.get("seed_selector", "frontier_diverse")

                # when graph is empty but fine is first, bootstrap from base_url/fine_stage_url
                if graph is None:
                    seed_url = fine_stage_url or base_stage_url
                    logger.info("Fine-grained bootstrap: graph empty, seeding from %s", seed_url)
                    graph = ReplayGraph(root_url=seed_url)
                    seeds = [
                        SeedNode(
                            source_node_id=0,
                            url=seed_url,
                            storage_state=None,
                            trace=[],
                            depth=0,
                        )
                    ]
                else:
                    payload = _graph_to_seed_payload(graph, max_depth=None)
                    seeds = _pick_seeds_from_lists(
                        payload["nodes"], payload["edges"], fine_selector, fine_seed_limit, visit_counts, iteration=iter_idx
                    )
                fine_limit = len(graph.nodes) + int(fine_explore_cfg.get("max_nodes", 64))
                if max_total_nodes:
                    fine_limit = min(fine_limit, max_total_nodes)
                fine_driver = fine_driver_conf.build(base_url=fine_stage_url, auth_dir=Path("auth")) if fine_driver_conf else None
                if fine_driver_manager and fine_driver:
                    fine_driver_manager.register(fine_driver)
                pre_fine_ids = set(graph.nodes.keys())
                fine_log_handler = _attach_stage_log(fine_stage_dir)
                fine_explorer = FineGrainedExplorer(
                    driver=fine_driver,
                    policy=fine_policy,
                    deduper=fine_deduper,
                    max_depth=int(fine_explore_cfg.get("max_depth", 1)),
                    max_nodes=fine_limit,
                    per_node=int(fine_explore_cfg.get("per_node", fine_explore_cfg.get("per_page", 4))),
                    node_output_dir=node_dir,
                    prompt_log_path=fine_stage_dir / "prompts.jsonl" if fine_stage_dir else None,
                    driver_manager=fine_driver_manager,
                    driver_factory=fine_driver_factory,
                    fingerprint_fn=fine_fp_fn,
                    stay_on_page=fine_stay_on_page,
                    concurrency=int(fine_explore_cfg.get("concurrency", 1)),
                    expected_node_dir=expected_node_dir,
                )
                try:
                    graph = fine_explorer.explore_from_seeds(fine_stage_url, seeds, str(base_output_path), base_graph=graph)
                    graph.save(fine_output_path)
                finally:
                    _detach_stage_log(fine_log_handler)
                try:
                    summary = collect_usage(getattr(fine_policy, "model", ""), [fine_policy])
                    (fine_stage_dir / "usage.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
                    logger.info(
                        "LLM usage (fine_policy): model=%s calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                        getattr(fine_policy, "model", ""),
                        summary.call_count,
                        summary.prompt_tokens,
                        summary.completion_tokens,
                        summary.estimated_cost,
                    )
                except Exception:
                    pass
                persist_stage_outputs(
                    stage_dir=fine_stage_dir,
                    stage_name=fine_stage.get("name", "fine_grained"),
                    graph=graph,
                    policy=fine_policy,
                    explorer=fine_explorer,
                    annotator=None,
                    selection_meta={
                        "strategy": fine_selector,
                        "seed_limit": fine_seed_limit,
                        "seed_count": len(seeds),
                    },
                    url_state_index=fine_explorer.url_state_index,
                )
                visit_counts.update(fine_explorer.visit_counts)
                new_fine_ids = set(graph.nodes.keys()) - pre_fine_ids
                for nid in new_fine_ids:
                    node = graph.nodes.get(nid)
                    if node is None:
                        continue
                    node.metadata.setdefault("origin", "fine_grained")
                    node.metadata["iteration"] = iter_idx
                write_graph_html(fine_output_path, fine_stage_dir / "graph.html")
                if hasattr(fine_explorer, "close"):
                    fine_explorer.close()
                if max_total_nodes and len(graph.nodes) >= max_total_nodes:
                    logger.info("Reached max_total_nodes=%d; stopping at end of iter %d", max_total_nodes, i + 1)
                    return True
                return False

            fine_first = False
            stage_list = (run_cfg.get("stages") or [])
            if bool(run_cfg.get("respect_stage_order", False)) and stage_list:
                first_name = (stage_list[0].get("name") or "").lower()
                fine_first = first_name in {"fine_grained", "fine", "fine-grained"}

            if fine_first:
                stop = _run_fine_stage()
                if stop:
                    break
                stop = _run_base_stage()
                if stop:
                    break
            else:
                stop = _run_base_stage()
                if stop:
                    break
                stop = _run_fine_stage()
                if stop:
                    break
            # update consolidated graph after each iteration (base-only or base+fine)
            final_path = run_root / "outward_graph.json"
            graph.save(final_path)
            write_graph_html(final_path, run_root / "graph.html")
        if graph:
            final_path = run_root / "outward_graph.json"
            graph.save(final_path)
            write_graph_html(final_path, run_root / "graph.html")
            for stage in task_stages:
                TaskSynthesisRunner(
                    stage_cfg=stage,
                    run_root=run_root,
                    pm_shared=self.pm_shared,
                    graph_path=final_path,
                    node_dir=node_dir,
                ).run()


def run_staged(config: Dict[str, Any]) -> None:
    cfg = copy.deepcopy(config)
    run_cfg = cfg.setdefault("run", {})
    run_cfg.setdefault("mode", "iterative")
    run_cfg.setdefault("iterations", 1)
    run_iterative(cfg)


def run_iterative(config: Dict[str, Any]) -> None:
    """
    Iterate base (ReplayTreeExplorer) and fine-grained (FineGrainedExplorer) stages
    until reaching max_total_nodes or hitting iteration count.
    """
    run_cfg = config.get("run") or {}
    base_urls_multi = run_cfg.get("base_urls")
    if base_urls_multi:
        if not isinstance(base_urls_multi, (list, tuple)):
            raise ValueError("run.base_urls must be a list of URLs.")
        for idx, url in enumerate(base_urls_multi):
            cfg_copy = copy.deepcopy(config)
            cfg_copy_run = cfg_copy.setdefault("run", {})
            cfg_copy_run.pop("base_urls", None)
            cfg_copy_run["base_url"] = url
            if not cfg_copy_run.get("run_id"):
                cfg_copy_run["run_id"] = _default_run_id(url, cfg_copy_run.get("run_id_prefix", ""))
            elif len(base_urls_multi) > 1:
                cfg_copy_run["run_id"] = f"{cfg_copy_run['run_id']}_{idx+1}"
            run_iterative(cfg_copy)
        return
    pm_shared = _build_prompt_manager(run_cfg.get("prompts") or {})
    IterativeRunner(config, pm_shared=pm_shared).run()
