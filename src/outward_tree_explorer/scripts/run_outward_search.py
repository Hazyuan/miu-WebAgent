from __future__ import annotations

import argparse
import logging
import shutil
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from outward_tree_explorer.browsergym_runner import BrowserGymRunner, HttpFetcher
from outward_tree_explorer.playwright_driver import PlaywrightDriver
from outward_tree_explorer.policy import CategoryLLMPolicy, HeuristicPolicy
from outward_tree_explorer.replay_tree import ReplayTreeExplorer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("outward-search")


def build_driver(mode: str, storage_state: str | None, timeout_ms: int):
    if mode == "browsergym":
        return BrowserGymRunner(
            headless=True,
            storage_state_path=storage_state,
            env_kwargs={},  # populated in main via kwargs
        )
    if mode == "http":
        return HttpFetcher(storage_state=storage_state)
    if mode == "playwright":
        return PlaywrightDriver(headless=True, storage_state=storage_state, timeout_ms=timeout_ms)
    raise ValueError(f"Unknown driver mode {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Outward tree search replay graph builder.")
    parser.add_argument("--base-url", required=True, help="Starting URL (e.g., http://52.15.66.76:4399)")
    parser.add_argument("--driver", default="http", choices=["http", "browsergym", "playwright"], help="Driver backend.")
    parser.add_argument("--storage-state", default=None, help="Optional Playwright storage_state JSON for cookies/auth.")
    parser.add_argument("--timeout-ms", type=int, default=30000, help="Playwright default timeout (ms) for BrowserGym driver.")
    parser.add_argument("--max-depth", type=int, default=2, help="Maximum depth to explore.")
    parser.add_argument("--max-nodes", type=int, default=32, help="Maximum number of nodes in the graph.")
    parser.add_argument("--per-page", type=int, default=5, help="Number of actions per page.")
    parser.add_argument("--output", default=None, help="Where to write the graph JSON. Default is auto under outputs/<site>_<timestamp>/outward_graph.json.")
    parser.add_argument("--node-dir", default=None, help="Directory to store per-node artifacts (meta + page HTML). Default is auto under outputs/<site>_<timestamp>/node_library.")
    parser.add_argument("--clean-output", action="store_true", help="Remove the auto output directory before running (only applies when using default paths).")
    parser.add_argument(
        "--policy",
        default="heuristic",
        choices=["heuristic", "category-llm"],
        help="Exploration policy. 'category-llm' uses OpenAI to分类并限量采样，减少同质元素。",
    )
    parser.add_argument("--llm-model", default="gpt-4o-mini", help="OpenAI model name for category LLM policy.")
    parser.add_argument("--max-per-category", type=int, default=2, help="category-llm: max items per semantic category.")
    return parser.parse_args()


def main():
    args = parse_args()
    auto_output, auto_node_dir = _default_paths(args.base_url)
    output_path = Path(args.output) if args.output else auto_output
    node_dir = Path(args.node_dir) if args.node_dir else auto_node_dir
    if args.clean_output and not args.output and not args.node_dir:
        # only wipe the auto directory to avoid accidental deletes
        shutil.rmtree(output_path.parent, ignore_errors=True)

    driver = build_driver(args.driver, storage_state=args.storage_state, timeout_ms=args.timeout_ms)
    if isinstance(driver, BrowserGymRunner):
        driver.env_kwargs["timeout"] = args.timeout_ms
        driver.nav_timeout_ms = args.timeout_ms
    if args.policy == "category-llm":
        policy = CategoryLLMPolicy(
            model=args.llm_model,
            per_page=args.per_page,
            max_per_category=args.max_per_category,
        )
    else:
        policy = HeuristicPolicy(per_page=args.per_page)
    explorer = ReplayTreeExplorer(
        driver=driver,
        policy=policy,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        per_page=args.per_page,
        node_output_dir=node_dir,
    )
    graph = explorer.explore(args.base_url)
    graph.save(output_path)
    logger.info(
        "Finished exploration: %d nodes, depth<=%d. Graph saved to %s",
        len(graph.nodes),
        args.max_depth,
        output_path,
    )


def _default_paths(base_url: str) -> tuple[Path, Path]:
    """
    Build a timestamped output dir per site to avoid overwriting runs.
    """
    parsed = urlparse(base_url)
    host = parsed.netloc or parsed.path.split("/")[0]
    slug = host.replace(":", "_").replace("/", "_") or "site"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path("outputs") / f"{slug}_{stamp}"
    return base_dir / "outward_graph.json", base_dir / "node_library"


if __name__ == "__main__":
    main()
