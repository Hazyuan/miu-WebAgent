from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path
from urllib.parse import urlparse

from ..drivers import BrowserGymRunner
from ..core.config import AnnotateConfig, DriverConfig, ExploreConfig, PolicyConfig
from ..env import load_env
from ..pipeline import ReplayTreeExplorer
from ..prompts import PromptManager
from ..scripts.visualize_graph import HTML_TEMPLATE, build_payload, load_graph

load_env()


class _ColorFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[41m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        color = self.COLORS.get(record.levelname, "")
        reset = self.RESET if color else ""
        return f"{color}{msg}{reset}"


def _setup_logging():
    handler = logging.StreamHandler()
    formatter = _ColorFormatter("[%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


_setup_logging()
logger = logging.getLogger("webtraverse-search")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Outward tree search replay graph builder.")
    parser.add_argument("--base-url", required=False, help="Starting URL (e.g., http://52.15.66.76:4399)")
    parser.add_argument(
        "--driver",
        default="http",
        choices=["http", "browsergym", "playwright", "scriptenv"],
        help="Driver backend. 'scriptenv' uses SynthAgent-style ScriptBrowserEnv to capture rich AX trees.",
    )
    parser.add_argument("--storage-state", default=None, help="Optional Playwright storage_state JSON for cookies/auth.")
    parser.add_argument("--timeout-ms", type=int, default=30000, help="Playwright default timeout (ms) for BrowserGym/ScriptEnv drivers.")
    parser.add_argument("--max-depth", type=int, default=4, help="Maximum depth to explore.")
    parser.add_argument("--max-nodes", type=int, default=96, help="Maximum number of nodes in the graph.")
    parser.add_argument("--per-page", type=int, default=8, help="Number of actions per page.")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of explorer workers (per-node expansion) to run in parallel.")
    parser.add_argument("--output", default=None, help="Where to write the graph JSON. Default is auto under outputs/<site>_<timestamp>/outward_graph.json.")
    parser.add_argument("--node-dir", default=None, help="Directory to store per-node artifacts (meta + page HTML). Default is auto under outputs/<site>_<timestamp>/node_library.")
    parser.add_argument("--clean-output", action="store_true", help="Remove the auto output directory before running (only applies when using default paths).")
    parser.add_argument(
        "--policy",
        default="heuristic",
        choices=["heuristic", "category-llm", "llm_action"],
        help="Exploration policy. 'category-llm' uses OpenAI to分类并限量采样，减少同质元素。",
    )
    parser.add_argument("--config", default=None, help="YAML config for staged runs.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override YAML values (repeatable), e.g. --set run.output_root=outputs",
    )
    parser.add_argument("--llm-model", default="gpt-4o-mini", help="OpenAI model name for category LLM policy.")
    parser.add_argument("--max-per-category", type=int, default=2, help="category-llm: max items per semantic category.")
    parser.add_argument(
        "--dedup-mode",
        default="dom",
        choices=["dom", "url", "both", "axtree"],
        help="Deduplication strategy: dom hash, url, both, or axtree.",
    )
    parser.add_argument("--annotate", action="store_true", help="Enable annotation (QA + action semantics) using prompts.")
    parser.add_argument("--prompts-dir", default="src/webtraverse/prompts/templates", help="Directory for prompt templates.")
    parser.add_argument("--prompt-overrides", default=None, help="JSON file to override prompts per name/site.")
    parser.add_argument("--prompt-site", default=None, help="Optional site key for prompt overrides.")
    parser.add_argument("--annotator-model", default=None, help="LLM model for annotation (defaults to llm-model if not set).")
    parser.add_argument("--allow-no-ax-id", action="store_true", help="Allow actions without AX ids (by default AX ids are required).")
    return parser.parse_args()


def _default_paths(base_url: str) -> tuple[Path, Path]:
    from ..core.config import _default_paths as _cfg_paths  # reuse helper

    return _cfg_paths(base_url)


def main():
    args = parse_args()
    if args.config:
        from ..pipeline.staged_runner import load_run_config, run_staged

        cfg = load_run_config(Path(args.config), args.set)
        run_staged(cfg)
        return
    if not args.base_url:
        raise SystemExit("--base-url is required unless --config is provided.")
    explore_cfg = ExploreConfig.from_args(args)
    driver_cfg = DriverConfig.from_args(args)
    policy_cfg = PolicyConfig.from_args(args)
    annotate_cfg = AnnotateConfig.from_args(args)

    output_path, node_dir = explore_cfg.resolve_paths()

    auth_dir = Path("auth")
    driver = driver_cfg.build(base_url=args.base_url, auth_dir=auth_dir)
    if isinstance(driver, BrowserGymRunner):
        driver.env_kwargs["timeout"] = args.timeout_ms
        driver.nav_timeout_ms = args.timeout_ms

    pm_shared = None
    if args.annotate or args.prompt_overrides or args.policy in {"category-llm", "llm_action"}:
        try:
            pm_shared = PromptManager.from_root(
                root=Path(args.prompts_dir).parent.parent,
                overrides_path=Path(args.prompt_overrides) if args.prompt_overrides else None,
                site=args.prompt_site,
            )
        except Exception as exc:
            logger.warning("Failed to load PromptManager, continuing without overrides: %s", exc)
            pm_shared = None

    policy = policy_cfg.build(prompt_manager=pm_shared)

    if pm_shared is not None:
        annotate_cfg.prompts_dir = str((Path(args.prompts_dir).parent.parent / "prompts" / "templates"))
        annotate_cfg.prompt_overrides = args.prompt_overrides
        annotate_cfg.prompt_site = args.prompt_site

    annotator = annotate_cfg.build()
    if annotate_cfg.enabled:
        if annotator and getattr(annotator, "llm_client", None):
            logger.info("Annotation enabled with model=%s", getattr(annotator.llm_client, "model", None))
        else:
            logger.warning("Annotation requested but LLM client unavailable; running dry.")
    explorer = ReplayTreeExplorer(
        driver=driver,
        policy=policy,
        dedup_mode=explore_cfg.dedup_mode,
        max_depth=explore_cfg.max_depth,
        max_nodes=explore_cfg.max_nodes,
        per_page=explore_cfg.per_page,
        node_output_dir=node_dir,
        annotator=annotator,
        require_ax_id=not args.allow_no_ax_id,
        concurrency=explore_cfg.concurrency,
        driver_factory=lambda: driver_cfg.build(base_url=args.base_url, auth_dir=auth_dir),
    )
    graph = explorer.explore(args.base_url)
    graph.save(output_path)
    _persist_aux_outputs(output_path, graph, policy, explorer)
    _generate_graph_html(output_path)
    _log_final_usage(policy)
    logger.info(
        "Finished exploration: %d nodes, depth<=%d. Graph saved to %s",
        len(graph.nodes),
        args.max_depth,
        output_path,
    )


def _persist_aux_outputs(output_path: Path, graph, policy, explorer):
    """
    Save additional artifacts: nodes.jsonl, edges.jsonl, stats (incl. token usage).
    """
    try:
        base_dir = output_path.parent
        nodes_path = base_dir / "nodes.jsonl"
        edges_path = base_dir / "edges.jsonl"
        stats_path = base_dir / "outward_stats.json"
        stats_alias_path = base_dir / "stats.json"
        db_status_path = base_dir / "db_status.json"

        with nodes_path.open("w", encoding="utf-8") as f:
            for n in graph.nodes.values():
                f.write(json.dumps(n.__dict__, ensure_ascii=False) + "\n")
        with edges_path.open("w", encoding="utf-8") as f:
            for e in graph.edges:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

        avg_depth = sum(n.depth for n in graph.nodes.values()) / max(1, len(graph.nodes))
        gpt_usage = {}
        if hasattr(policy, "total_prompt_tokens"):
            gpt_usage = {
                "prompt_tokens": getattr(policy, "total_prompt_tokens", 0),
                "completion_tokens": getattr(policy, "total_completion_tokens", 0),
                "call_count": getattr(policy, "call_count", 0),
            }
        stats = {
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "avg_depth": avg_depth,
            "max_depth": max(n.depth for n in graph.nodes.values()) if graph.nodes else 0,
            "gpt_usage": gpt_usage,
            "selection_state": str(getattr(explorer, "selection_state_path", "")),
            "interrupted": bool(getattr(explorer, "_interrupted", False)),
        }
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        # also emit stats.json for compatibility with staged outputs
        stats_alias_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        db_status = {
            "status_counts": {"total": len(graph.nodes)},
            "avg_depth_per_traj": {"total": avg_depth},
            "avg_low_actions_per_task": {},
        }
        db_status_path.write_text(json.dumps(db_status, indent=2), encoding="utf-8")
        logger.info("Saved auxiliary outputs to %s", base_dir)
    except Exception as exc:
        logger.warning("Failed to persist auxiliary outputs: %s", exc)


def _generate_graph_html(graph_path: Path):
    """
    Build a quick visualization HTML alongside the graph.
    """
    try:
        graph = load_graph(graph_path)
        payload = build_payload(graph)
        html = (
            HTML_TEMPLATE.replace("__NODES__", json.dumps(payload["nodes"]))
            .replace("__EDGES__", json.dumps(payload["edges"]))
        )
        html_path = graph_path.parent / "graph.html"
        html_path.write_text(html, encoding="utf-8")
        logger.info("Saved graph visualization to %s", html_path)
    except Exception as exc:
        logger.warning("Failed to generate graph visualization: %s", exc)


def _log_final_usage(policy):
    try:
        prompt_tokens = getattr(policy, "total_prompt_tokens", 0)
        completion_tokens = getattr(policy, "total_completion_tokens", 0)
        calls = getattr(policy, "call_count", 0)
        logger.info(
            "LLM total usage: calls=%s prompt_tokens=%s completion_tokens=%s",
            calls,
            prompt_tokens,
            completion_tokens,
        )
    except Exception as exc:
        logger.warning("Failed to log final usage: %s", exc)


if __name__ == "__main__":
    main()
