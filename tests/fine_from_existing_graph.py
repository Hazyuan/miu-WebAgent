from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from webtraverse.core import Deduper, ReplayGraph, canonicalize_url
from webtraverse.core.config import DriverConfig, PolicyConfig
from webtraverse.core.dedup_policy import resolve_fingerprint
from webtraverse.env import load_env
from webtraverse.pipeline.fine_grained import FineGrainedExplorer, SeedNode, load_seed_graph, select_all_diverse, select_frontier_diverse
from webtraverse.pipeline.output import persist_stage_outputs, write_graph_html
from webtraverse.pipeline.staged_runner import load_run_config
from webtraverse.prompts import PromptManager


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(levelname)s] %(name)s: %(message)s",
    )


def _default_run_id(prefix: str = "fine_from_graph") -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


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
        logging.getLogger(__name__).warning("Failed to load PromptManager, continuing without overrides: %s", exc)
        return None


def _pick_fine_stage(stages: list[Dict[str, Any]]) -> Dict[str, Any]:
    for stage in stages:
        name = (stage.get("name") or "").lower()
        kind = (stage.get("kind") or "").lower()
        if "fine" in name or "fine" in kind:
            return stage
    if not stages:
        raise ValueError("No stages found in config.")
    return stages[0]


def _load_visit_counts(seed_graph_path: Path) -> Dict[str, int]:
    selection_state = seed_graph_path.parent / "selection_state.json"
    if not selection_state.exists():
        return {}
    try:
        data = selection_state.read_text(encoding="utf-8")
        return (json.loads(data) or {}).get("visit_counts", {}) or {}
    except Exception:
        return {}


def _select_seeds(
    nodes: list[Dict[str, Any]],
    edges: list[Dict[str, Any]],
    selector: str,
    limit: int,
    visit_counts: Dict[str, int],
    iteration: Optional[int] = None,
) -> list[SeedNode]:
    if selector in {"frontier_diverse", "frontier"}:
        return select_frontier_diverse(nodes, edges, limit, visit_counts)
    if selector in {"all_diverse", "all"}:
        return select_all_diverse(nodes, limit, visit_counts)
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
            for n in fine_nodes[:limit]
        ]
    return select_frontier_diverse(nodes, edges, limit, visit_counts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fine-grained exploration from an existing graph.")
    parser.add_argument("--config", default="configs/shopadmin_fine_then_base.yaml")
    parser.add_argument("--seed-graph", required=True, help="Path to outward_graph.json from a previous run.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--storage-state", default=None)
    parser.add_argument("--seed-selector", default=None)
    parser.add_argument("--seed-limit", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    _setup_logging(args.log_level)

    seed_graph_path = Path(args.seed_graph)
    seed_payload = load_seed_graph(seed_graph_path)
    nodes = seed_payload.get("nodes", [])
    edges = seed_payload.get("edges", [])
    base_url = seed_payload.get("root_url") or ""

    cfg = load_run_config(Path(args.config), [])
    run_cfg = cfg.get("run") or {}
    stages = run_cfg.get("stages") or []
    fine_stage = _pick_fine_stage(stages)

    if not base_url:
        base_url = fine_stage.get("base_url") or run_cfg.get("base_url") or ""
    if not base_url:
        raise ValueError("base_url is required (use run.base_url in config or provide a graph with root_url).")

    output_root = Path(args.output_root or run_cfg.get("output_root") or "outputs")
    run_id = args.run_id or _default_run_id()
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    node_dir = run_root / "node_library"

    stage_name = fine_stage.get("name") or "fine_grained"
    stage_dir = run_root / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)

    prompts_cfg = run_cfg.get("prompts") or {}
    prompt_manager = _build_prompt_manager(prompts_cfg)

    fine_explore_cfg = fine_stage.get("explore", {}) or {}
    fine_policy_cfg = fine_stage.get("policy", {}) or {}
    max_nodes = int(fine_explore_cfg.get("max_nodes", 64))
    max_depth = int(fine_explore_cfg.get("max_depth", 1))
    per_node = int(fine_explore_cfg.get("per_node", fine_explore_cfg.get("per_page", 4)))
    stay_on_page = bool(fine_explore_cfg.get("stay_on_page", False))
    dedup_mode = fine_explore_cfg.get("dedup_mode", "axtree")
    concurrency = int(fine_explore_cfg.get("concurrency", 1))

    policy = PolicyConfig(
        name=fine_policy_cfg.get("name", "llm_action"),
        model=fine_policy_cfg.get("model", "gpt-4o-mini"),
        per_page=per_node,
        max_per_category=int(fine_policy_cfg.get("max_per_category", 2)),
        category_input=fine_policy_cfg.get("category_input", "axtree+actions"),
    ).build(prompt_manager=prompt_manager)

    driver_cfg = {**(run_cfg.get("driver") or {}), **(fine_stage.get("driver") or {})}
    if args.storage_state:
        driver_cfg["storage_state"] = args.storage_state
    driver_conf = DriverConfig(
        mode=driver_cfg.get("mode", "scriptenv"),
        storage_state=driver_cfg.get("storage_state"),
        timeout_ms=int(driver_cfg.get("timeout_ms", 30000)),
        include_url_in_axtree=bool(driver_cfg.get("include_url_in_axtree", False)),
        post_action_poll_ms=int(driver_cfg.get("post_action_poll_ms", 400)),
        post_action_max_polls=int(driver_cfg.get("post_action_max_polls", 3)),
    )
    driver = driver_conf.build(base_url=base_url, auth_dir=Path("auth"))
    driver_factory = lambda: driver_conf.build(base_url=base_url, auth_dir=Path("auth"))

    visit_counts = _load_visit_counts(seed_graph_path)
    selector = args.seed_selector or fine_stage.get("seed_selector", "frontier_diverse")
    limit = args.seed_limit if args.seed_limit is not None else int(fine_stage.get("seed_limit", 32))
    seeds = _select_seeds(nodes, edges, selector, limit, visit_counts)
    if not seeds:
        raise ValueError("No seeds selected; adjust --seed-selector/--seed-limit.")

    deduper = Deduper(dedup_mode=dedup_mode)
    fingerprint_fn = resolve_fingerprint(dedup_mode)
    graph = ReplayGraph.from_dict(seed_payload)

    explorer = FineGrainedExplorer(
        driver=driver,
        policy=policy,
        deduper=deduper,
        max_depth=max_depth,
        max_nodes=max_nodes + len(graph.nodes),
        per_node=per_node,
        node_output_dir=node_dir,
        prompt_log_path=stage_dir / "prompts.jsonl",
        fingerprint_fn=fingerprint_fn,
        stay_on_page=stay_on_page,
        concurrency=concurrency,
        driver_factory=driver_factory,
    )
    graph = explorer.explore_from_seeds(base_url, seeds, str(seed_graph_path), base_graph=graph)

    graph_path = stage_dir / "outward_graph.json"
    graph.save(graph_path)
    persist_stage_outputs(
        stage_dir=stage_dir,
        stage_name=stage_name,
        graph=graph,
        policy=policy,
        explorer=explorer,
        annotator=None,
        selection_meta={"seed_count": len(seeds), "seed_selector": selector},
        url_state_index=explorer.url_state_index,
    )
    write_graph_html(graph_path, stage_dir / "graph.html")
    explorer.close()

    urls = sorted({canonicalize_url(n.url) for n in graph.nodes.values()})
    logging.getLogger(__name__).info(
        "fine-from-graph done: seeds=%d nodes=%d edges=%d unique_urls=%d output=%s",
        len(seeds),
        len(graph.nodes),
        len(graph.edges),
        len(urls),
        stage_dir,
    )


if __name__ == "__main__":
    main()
