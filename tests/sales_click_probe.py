from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webtraverse.core.text import normalize_text
from webtraverse.drivers.scriptenv import ScriptEnvDriver
from webtraverse.env import load_env


@dataclass
class SimpleInteraction:
    action_type: str
    ax_id: str
    description: str = ""
    selector: str = ""
    target_url: str | None = None
    text_hint: str | None = None


def _find_menu_id(ax_nodes: list[dict], label: str) -> str | None:
    label_norm = normalize_text(label).lower()
    for node in ax_nodes:
        role = normalize_text(node.get("role") or "").lower()
        if role not in {"link", "menuitem", "button", "tab"}:
            continue
        name = normalize_text(node.get("name") or "").lower()
        if not name:
            continue
        if name == label_norm or label_norm in name:
            return str(node.get("id"))
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe AXTree change after clicking SALES.")
    parser.add_argument("--base-url", default="http://52.15.66.76:7780/admin")
    parser.add_argument("--storage-state", default=None)
    parser.add_argument("--label", default="SALES")
    parser.add_argument("--output-dir", default="outputs/sales_click_probe")
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    driver = ScriptEnvDriver(
        headless=True,
        storage_state=args.storage_state,
        timeout_ms=120000,
    )
    try:
        obs = driver.reset(args.base_url)
        before_text = obs.ax_tree_text or ""
        before_nodes = len(getattr(obs, "ax_nodes", []) or [])
        ax_nodes = getattr(obs, "ax_nodes", []) or []
        sales_id = _find_menu_id(ax_nodes, args.label)
        if not sales_id:
            candidates = []
            for node in ax_nodes:
                role = normalize_text(node.get("role") or "").lower()
                if role not in {"link", "menuitem", "button", "tab"}:
                    continue
                name = normalize_text(node.get("name") or "")
                if name:
                    candidates.append({"id": node.get("id"), "role": role, "name": name})
            debug = {
                "error": f"Unable to find label={args.label!r}.",
                "page_url": obs.url,
                "candidate_count": len(candidates),
                "candidates_sample": candidates[:40],
            }
            (out_dir / "missing_label.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
            print(json.dumps(debug, indent=2))
            return

        inter = SimpleInteraction(action_type="click", ax_id=sales_id, description=args.label)
        next_obs = driver.act(inter)
        after_text = next_obs.ax_tree_text or ""
        after_nodes = len(getattr(next_obs, "ax_nodes", []) or [])

        def _has_name(name: str) -> bool:
            for node in getattr(next_obs, "ax_nodes", []) or []:
                if normalize_text(node.get("name") or "") == name:
                    return True
            return name in after_text

        result = {
            "base_url": args.base_url,
            "label": args.label,
            "ax_id": sales_id,
            "before_url": obs.url,
            "after_url": next_obs.url,
            "before_nodes": before_nodes,
            "after_nodes": after_nodes,
            "axtree_changed": before_text != after_text,
            "menu_items_found": {
                "Shipments": _has_name("Shipments"),
                "Credit Memos": _has_name("Credit Memos"),
                "Invoices": _has_name("Invoices"),
            },
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out_dir / "before_axtree.txt").write_text(before_text, encoding="utf-8")
        (out_dir / "after_axtree.txt").write_text(after_text, encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        driver.close()


if __name__ == "__main__":
    main()
