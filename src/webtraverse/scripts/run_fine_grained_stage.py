"""
Entrypoint for running only the fine-grained exploration stage (FineGrainedExplorer) using a YAML config.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from webtraverse.env import load_env
from webtraverse.pipeline.staged_runner import load_run_config, run_fine_grained_stage

load_env()


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the fine-grained exploration stage (FineGrainedExplorer) from a YAML config.",
    )
    parser.add_argument("--config", required=True, help="Path to YAML config describing the fine-grained stage.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override YAML values (repeatable), e.g. --set run.run_id=shopping_fine",
    )
    return parser.parse_args()


def main() -> None:
    _setup_logging()
    args = parse_args()
    cfg = load_run_config(Path(args.config), args.set)
    run_fine_grained_stage(cfg)


if __name__ == "__main__":
    main()
