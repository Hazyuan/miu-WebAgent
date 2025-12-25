from __future__ import annotations

import argparse
import json
from pathlib import Path

from webtraverse.core import canonicalize_url
from webtraverse.core.config import DriverConfig
from webtraverse.env import load_env
from webtraverse.extractors import extract_interactions_ax


def _summarize(items, limit: int):
    out = []
    for inter in items[:limit]:
        out.append(
            {
                "action_type": inter.action_type,
                "ax_id": inter.ax_id,
                "description": inter.description,
                "target_url": inter.target_url,
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split AXTree interactions by navigation vs in-page.")
    parser.add_argument("--base-url", default="http://52.15.66.76:7780/admin")
    parser.add_argument("--storage-state", default=None)
    parser.add_argument("--timeout-ms", type=int, default=120000)
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()

    driver_conf = DriverConfig(
        mode="scriptenv",
        storage_state=args.storage_state,
        timeout_ms=args.timeout_ms,
        include_url_in_axtree=False,
    )
    driver = driver_conf.build(base_url=args.base_url, auth_dir=Path("auth"))
    try:
        obs = driver.reset(args.base_url)
        interactions = extract_interactions_ax(obs.ax_nodes, max_candidates=args.max_candidates)
        current = canonicalize_url(obs.url)
        nav = []
        same_url = []
        no_url = []
        for inter in interactions:
            if inter.target_url:
                if canonicalize_url(inter.target_url) == current:
                    same_url.append(inter)
                else:
                    nav.append(inter)
            else:
                no_url.append(inter)

        result = {
            "current_url": obs.url,
            "counts": {
                "total": len(interactions),
                "nav_new_url": len(nav),
                "nav_same_url": len(same_url),
                "no_url": len(no_url),
            },
            "samples": {
                "nav_new_url": _summarize(nav, args.sample),
                "nav_same_url": _summarize(same_url, args.sample),
                "no_url": _summarize(no_url, args.sample),
            },
            "full_nav_same_url": _summarize(same_url, len(same_url)),
        }
        payload = json.dumps(result, indent=2)
        print(payload)
        if args.output:
            output_path = Path(args.output)
            output_path.write_text(payload, encoding="utf-8")
            same_url_path = output_path.with_name(f"{output_path.stem}_same_url.json")
            same_url_payload = json.dumps(_summarize(same_url, len(same_url)), indent=2)
            same_url_path.write_text(same_url_payload, encoding="utf-8")
    finally:
        try:
            driver.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
