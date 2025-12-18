from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

from ..env import load_env

load_env()


def ensure_webarena_env(export_path: Path | None):
    """
    Load WA_* env vars if an export.sh is provided.
    """
    if export_path and export_path.exists():
        os.system(f". {export_path} >/dev/null 2>&1")  # best-effort, avoids subprocess churn
    # BrowserGym's WebArenaInstance expects WA_* variables
    for key in ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE"):
        if f"WA_{key}" not in os.environ and key in os.environ:
            os.environ[f"WA_{key}"] = os.environ[key]


def prepare_storage_state(site: str, output: Path, export_path: Path | None):
    ensure_webarena_env(export_path)
    from browsergym.webarena.instance import WebArenaInstance

    instance = WebArenaInstance()
    output.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()
        instance.ui_login(site=site, page=page)
        context.storage_state(path=str(output))
        browser.close()


def main():
    parser = argparse.ArgumentParser(description="Generate Playwright storage_state for WebArena sites using built-in UI login.")
    parser.add_argument("--site", required=True, choices=["shopping", "shopping_admin", "gitlab", "reddit", "wikipedia", "map"], help="Site to login.")
    parser.add_argument("--output", required=True, help="Path to save storage_state JSON.")
    parser.add_argument("--export", default=None, help="Optional path to export.sh to load WA_* environment variables.")
    args = parser.parse_args()

    prepare_storage_state(args.site, Path(args.output), Path(args.export) if args.export else None)
    print(f"Saved storage_state for {args.site} to {args.output}")


if __name__ == "__main__":
    main()
