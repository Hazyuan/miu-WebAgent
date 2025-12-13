from __future__ import annotations

import argparse
import logging
from pathlib import Path

from outward_tree_explorer.browsergym_runner import BrowserGymRunner, HttpFetcher
from outward_tree_explorer.playwright_driver import PlaywrightDriver
from outward_tree_explorer.policy import HeuristicPolicy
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
    parser.add_argument("--output", default="outputs/outward_graph.json", help="Where to write the graph JSON.")
    return parser.parse_args()


def main():
    args = parse_args()
    driver = build_driver(args.driver, storage_state=args.storage_state, timeout_ms=args.timeout_ms)
    if isinstance(driver, BrowserGymRunner):
        driver.env_kwargs["timeout"] = args.timeout_ms
        driver.nav_timeout_ms = args.timeout_ms
    policy = HeuristicPolicy(per_page=args.per_page)
    explorer = ReplayTreeExplorer(
        driver=driver,
        policy=policy,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        per_page=args.per_page,
    )
    graph = explorer.explore(args.base_url)
    out_path = Path(args.output)
    graph.save(out_path)
    logger.info(
        "Finished exploration: %d nodes, depth<=%d. Graph saved to %s",
        len(graph.nodes),
        args.max_depth,
        out_path,
    )


if __name__ == "__main__":
    main()
