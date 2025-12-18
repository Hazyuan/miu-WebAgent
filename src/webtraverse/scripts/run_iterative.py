"""
Entrypoint for running iterative base + fine-grained exploration loops from a YAML config.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from webtraverse.env import load_env
from webtraverse.pipeline.staged_runner import load_run_config, run_iterative

load_env()


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run iterative base+fine-grained exploration (ReplayTreeExplorer + FineGrainedExplorer) from a YAML config.",
    )
    parser.add_argument("--config", required=True, help="Path to YAML config describing both stages.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override YAML values (repeatable), e.g. --set run.run_id=shopping_loop --set run.iterations=3",
    )
    return parser.parse_args()


def main() -> None:
    _setup_logging()
    args = parse_args()
    cfg = load_run_config(Path(args.config), args.set)
    run_iterative(cfg)


if __name__ == "__main__":
    main()
