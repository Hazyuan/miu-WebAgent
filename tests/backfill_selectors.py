from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from webtraverse.extractors.elements import build_dom_candidates, resolve_selector_from_candidates


logger = logging.getLogger(__name__)


def _resolve_node_dir(raw: str) -> Path:
    p = Path(raw)
    if p.name != "node_library" and (p / "node_library").exists():
        p = p / "node_library"
    if not p.exists():
        raise SystemExit(f"node_library not found: {p}")
    return p


def _load_meta(meta_path: Path) -> Dict[str, Any]:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _write_meta(meta_path: Path, data: Dict[str, Any]) -> None:
    meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _iter_meta_paths(node_dir: Path) -> Iterable[Path]:
    yield from sorted(node_dir.glob("node_*/meta.json"), key=lambda p: p.parent.name)


def _should_replace(selector: str, xpath: str) -> bool:
    if not selector and not xpath:
        return True
    if selector.startswith("text="):
        return True
    if selector and not xpath:
        return True
    if xpath and not selector:
        return True
    return False


def _update_actions(
    actions: List[Dict[str, Any]],
    dom_candidates: List[Dict[str, Any]],
) -> Tuple[int, int]:
    total = 0
    updated = 0
    for step in actions:
        if not isinstance(step, dict):
            continue
        action_type = (step.get("action_type") or "").lower()
        if action_type not in {"click", "type"}:
            continue
        desc = (step.get("description") or "").strip()
        if not desc:
            continue
        selector = (step.get("selector") or "").strip()
        xpath = (step.get("xpath") or "").strip()
        if not _should_replace(selector, xpath):
            continue
        total += 1
        new_selector, new_xpath = resolve_selector_from_candidates(desc, action_type, dom_candidates)
        if not new_selector and not new_xpath:
            continue
        if new_selector:
            step["selector"] = new_selector
        if new_xpath:
            step["xpath"] = new_xpath
        updated += 1
    return total, updated


def _backfill_node(meta_path: Path, dry_run: bool) -> Tuple[bool, int, int]:
    data = _load_meta(meta_path)
    meta = data.get("metadata") or {}
    actions = meta.get("replay_actions") or []
    if not actions:
        return False, 0, 0
    html_path = meta_path.parent / "page.html"
    if not html_path.exists():
        return False, 0, 0
    html = html_path.read_text(encoding="utf-8")
    if not html.strip():
        return False, 0, 0
    dom_candidates = build_dom_candidates(html)
    if not dom_candidates:
        return False, 0, 0
    total, updated = _update_actions(actions, dom_candidates)
    if updated <= 0:
        return False, total, updated
    if not dry_run:
        meta["replay_actions"] = actions
        data["metadata"] = meta
        _write_meta(meta_path, data)
    return True, total, updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill CSS/XPath selectors for replay_actions using saved page.html.")
    parser.add_argument("--node-dir", required=True, help="Path to node_library or its parent output dir.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report, but do not write changes.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    node_dir = _resolve_node_dir(args.node_dir)
    touched = 0
    total_candidates = 0
    total_updated = 0
    for meta_path in _iter_meta_paths(node_dir):
        changed, total, updated = _backfill_node(meta_path, args.dry_run)
        if total:
            total_candidates += total
            total_updated += updated
        if changed:
            touched += 1
            logger.info("Updated %s (matched %d/%d)", meta_path.parent.name, updated, total)
    logger.info(
        "Backfill done. nodes_touched=%d actions_matched=%d/%d dry_run=%s",
        touched,
        total_updated,
        total_candidates,
        args.dry_run,
    )


if __name__ == "__main__":
    main()
