from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure the project src/ is on sys.path when running as a script.
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webtraverse.core import canonicalize_url, fingerprint_axtree, fingerprint_dom
from webtraverse.core.accessibility import normalize_axtree_for_hash, strip_url_from_ax_tree
from webtraverse.core.config import _ensure_storage_state
from webtraverse.drivers.scriptenv import ScriptEnvDriver


logger = logging.getLogger(__name__)


def _resolve_node_dir(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        repo_candidate = (REPO_ROOT / p).resolve()
        p = repo_candidate if repo_candidate.exists() else p.resolve()
    if p.name != "node_library" and (p / "node_library").exists():
        p = p / "node_library"
    if not p.exists():
        raise SystemExit(f"node_library not found: {p}")
    return p


def _load_node_meta(node_dir: Path) -> Dict[int, Dict[str, Any]]:
    nodes: Dict[int, Dict[str, Any]] = {}
    for meta_path in sorted(node_dir.glob("node_*/meta.json"), key=lambda p: p.parent.name):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping %s: %s", meta_path, exc)
            continue
        node_id = data.get("node_id")
        if node_id is None:
            continue
        meta = data.get("metadata") or {}
        nodes[int(node_id)] = {
            "node_id": int(node_id),
            "url": data.get("url") or "",
            "dom_hash": data.get("dom_hash") or "",
            "ax_tree_text": data.get("ax_tree_text") or "",
            "storage_state": data.get("storage_state"),
            "metadata": meta,
            "replay_actions": meta.get("replay_actions") or [],
            "replay_root_url": meta.get("replay_root_url") or "",
        }
    return nodes


def _hash_obs(obs, use_axtree: bool) -> str:
    if use_axtree and getattr(obs, "ax_tree_text", None):
        base = fingerprint_axtree(getattr(obs, "ax_tree_text") or "")
    else:
        base = fingerprint_dom(getattr(obs, "html", "") or "")
    payload = f"{canonicalize_url(getattr(obs, 'url', '') or '')}|{base}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_VOLATILE_ROLES_RE = re.compile(r"(?m)^(\s*)(?:\[\d+\]\s+)?(StaticText|row|cell)\s+.*$")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_URL_RE = re.compile(r"https?://\S+")


def _soft_axtree_hash(axtree_text: str) -> str:
    if not axtree_text:
        return ""
    cleaned = strip_url_from_ax_tree(axtree_text)
    cleaned = _URL_RE.sub("<url>", cleaned)
    cleaned = normalize_axtree_for_hash(cleaned)
    cleaned = _VOLATILE_ROLES_RE.sub(r"\1\2", cleaned)
    cleaned = _NUMBER_RE.sub("<num>", cleaned)
    return fingerprint_axtree(cleaned)


def _select_nodes(
    all_nodes: Dict[int, Dict[str, Any]],
    node_ids: Optional[List[int]],
    sample: Optional[int],
) -> List[Dict[str, Any]]:
    if node_ids:
        selected = []
        for nid in node_ids:
            node = all_nodes.get(nid)
            if node is None:
                logger.warning("node_id %s not found in node_library", nid)
                continue
            selected.append(node)
        return selected
    candidates = [n for n in all_nodes.values() if n.get("replay_actions")]
    if sample:
        sample = min(sample, len(candidates))
        return random.sample(candidates, sample) if sample > 0 else []
    return candidates


def _dump_axtree(obs, dump_dir: Path, node_id: int, filename: str = "axtree.txt") -> str:
    axtree_text = getattr(obs, "ax_tree_text", "") or ""
    if not axtree_text:
        return ""
    node_dir = dump_dir / f"node_{node_id}"
    node_dir.mkdir(parents=True, exist_ok=True)
    out_path = node_dir / filename
    out_path.write_text(axtree_text, encoding="utf-8")
    return str(out_path)


def _write_axtree_diff(before_text: str, after_text: str, dump_dir: Path, node_id: int) -> str:
    if not before_text or not after_text:
        return ""
    import difflib

    node_dir = dump_dir / f"node_{node_id}"
    node_dir.mkdir(parents=True, exist_ok=True)
    out_path = node_dir / "axtree_diff.txt"
    diff = difflib.unified_diff(before_text.splitlines(), after_text.splitlines(), lineterm="")
    out_path.write_text("\n".join(diff), encoding="utf-8")
    return str(out_path)


def _prepare_storage_state(
    base_url: str,
    storage_state: Optional[str],
    auth_dir: Path,
    ensure_login: bool,
) -> Optional[str]:
    if not ensure_login:
        return storage_state
    try:
        return _ensure_storage_state(base_url, storage_state, auth_dir)
    except Exception as exc:
        logger.warning("Auto-login failed for base_url=%s: %s", base_url, exc)
        return storage_state


def _run_replay(
    driver: ScriptEnvDriver,
    node: Dict[str, Any],
    max_actions: Optional[int],
    storage_state: Optional[str],
    dump_dir: Path,
    auth_dir: Path,
    ensure_login: bool,
    replay_retries: int,
    no_compare: bool,
    inject_selector: bool,
) -> Dict[str, Any]:
    node_id = node["node_id"]
    actions = list(node.get("replay_actions") or [])
    if max_actions is not None:
        actions = actions[: max_actions]
    if not actions:
        return {"node_id": node_id, "status": "skipped", "reason": "no_replay_actions"}
    if inject_selector:
        for step in actions:
            if not isinstance(step, dict):
                continue
            if step.get("selector"):
                continue
            desc = (step.get("description") or "").strip()
            if desc:
                step["selector"] = f"text={desc}"

    base_url = node.get("replay_root_url") or node.get("url") or ""
    if not base_url:
        return {"node_id": node_id, "status": "skipped", "reason": "missing_base_url"}

    attempts = 0
    last_error = None
    while attempts <= max(0, replay_retries):
        attempts += 1
        state = _prepare_storage_state(base_url, storage_state or node.get("storage_state"), auth_dir, ensure_login)
        try:
            driver.restore(base_url, state)
            base_obs, _ = driver.replay_actions([], trace=True)
            before_axtree = getattr(base_obs, "ax_tree_text", "") or ""
            before_axtree_path = _dump_axtree(base_obs, dump_dir, node_id, filename="axtree_before.txt")
            obs, steps = driver.replay_actions(actions, trace=True)
            dom_hash = _hash_obs(obs, use_axtree=False)
            ax_hash = _hash_obs(obs, use_axtree=True)
            axtree_path = _dump_axtree(obs, dump_dir, node_id, filename="axtree_after.txt")
            after_axtree = getattr(obs, "ax_tree_text", "") or ""
            axtree_diff_path = _write_axtree_diff(before_axtree, after_axtree, dump_dir, node_id)
            expected = node.get("dom_hash") or ""
            strict_match = expected in {dom_hash, ax_hash} if expected else None
            expected_ax = node.get("ax_tree_text") or ""
            soft_expected = _soft_axtree_hash(expected_ax) if expected_ax else ""
            observed_ax = getattr(obs, "ax_tree_text", "") or ""
            soft_observed = _soft_axtree_hash(observed_ax) if observed_ax else ""
            soft_match = bool(soft_expected and soft_observed and soft_expected == soft_observed)
            matched = strict_match
            if strict_match is False and soft_match:
                matched = True
            if no_compare:
                matched = None
                strict_match = None
                soft_match = None
            if matched is False and attempts <= replay_retries:
                logger.warning("Replay mismatch node_id=%s; retrying after re-login (attempt %d)", node_id, attempts)
                continue
            return {
                "node_id": node_id,
                "status": "ok",
                "url": getattr(obs, "url", ""),
                "expected_dom_hash": expected,
                "observed_dom_hash": dom_hash,
                "observed_ax_hash": ax_hash,
                "soft_expected_ax_hash": soft_expected,
                "soft_observed_ax_hash": soft_observed,
                "axtree_before_path": before_axtree_path,
                "axtree_after_path": axtree_path,
                "axtree_diff_path": axtree_diff_path,
                "match": matched,
                "strict_match": strict_match,
                "soft_match": soft_match,
                "steps": steps,
                "actions": len(actions),
                "attempts": attempts,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempts <= replay_retries:
                logger.warning("Replay failed node_id=%s; retrying after re-login: %s", node_id, exc)
                continue
            break
    return {"node_id": node_id, "status": "error", "error": last_error or "unknown", "attempts": attempts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay-check nodes from an existing node_library directory.")
    parser.add_argument("--node-dir", required=True, help="Path to node_library or its parent output dir.")
    parser.add_argument("--node-ids", nargs="*", type=int, default=None, help="Specific node_ids to replay.")
    parser.add_argument("--sample", type=int, default=None, help="Random sample size from nodes with replay_actions.")
    parser.add_argument("--max-actions", type=int, default=None, help="Max replay steps per node.")
    parser.add_argument("--storage-state", default=None, help="Storage state json path for login, if needed.")
    head_group = parser.add_mutually_exclusive_group()
    head_group.add_argument("--headed", action="store_true", help="Run browser with a visible window.")
    head_group.add_argument("--headless", action="store_true", help="Force headless mode.")
    parser.add_argument("--timeout-ms", type=int, default=120000, help="Driver timeout in ms.")
    parser.add_argument("--sleep-after-action", type=float, default=0.5, help="Sleep after each action.")
    parser.add_argument("--nav-retries", type=int, default=2, help="Navigation retry count.")
    parser.add_argument("--report", default=None, help="Write results to a JSONL file.")
    parser.add_argument(
        "--dump-dir",
        default=None,
        help="Directory to store replayed axtree.txt (default: <node_dir>/../replay_debug).",
    )
    parser.add_argument("--no-compare", action="store_true", help="Skip strict/soft hash comparison.")
    parser.add_argument("--inject-selector", action="store_true", help="Inject text selectors when missing.")
    login_group = parser.add_mutually_exclusive_group()
    login_group.add_argument("--ensure-login", action="store_true", help="Auto-login before replay (default).")
    login_group.add_argument("--no-login", action="store_true", help="Disable auto-login and reuse storage_state only.")
    parser.add_argument("--auth-dir", default="auth", help="Auth folder for storage states (default: auth).")
    parser.add_argument("--replay-retries", type=int, default=1, help="Retry count when replay fails or mismatches.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    node_dir = _resolve_node_dir(args.node_dir)
    all_nodes = _load_node_meta(node_dir)
    selected = _select_nodes(all_nodes, args.node_ids, args.sample)
    if not selected:
        logger.info("No nodes selected for replay from %s", node_dir)
        return

    headless = True
    if args.headed:
        headless = False
    elif args.headless:
        headless = True
    dump_dir = Path(args.dump_dir) if args.dump_dir else (node_dir.parent / "replay_debug")
    dump_dir.mkdir(parents=True, exist_ok=True)
    auth_dir = Path(args.auth_dir)
    ensure_login = not args.no_login
    driver = ScriptEnvDriver(
        headless=headless,
        storage_state=args.storage_state,
        sleep_after_action=args.sleep_after_action,
        timeout_ms=args.timeout_ms,
        nav_retries=args.nav_retries,
    )
    results: List[Dict[str, Any]] = []
    try:
        for node in selected:
            result = _run_replay(
                driver,
                node,
                args.max_actions,
                args.storage_state,
                dump_dir,
                auth_dir,
                ensure_login,
                args.replay_retries,
                args.no_compare,
                args.inject_selector,
            )
            results.append(result)
            logger.info("node_id=%s status=%s match=%s", result.get("node_id"), result.get("status"), result.get("match"))
    finally:
        try:
            driver.close()
        except Exception:
            pass

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info("Replay report written to %s", report_path)


if __name__ == "__main__":
    main()
