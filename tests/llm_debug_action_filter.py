from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from urllib.parse import urlparse, urlunparse


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url or "")
    clean_path = parsed.path or "/"
    if clean_path != "/" and clean_path.endswith("/"):
        clean_path = clean_path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, clean_path, "", "", ""))


def _extract_text(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and "text" in c:
                    parts.append(c["text"])
                elif isinstance(c, str):
                    parts.append(c)
        elif isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def _extract_between(line: str, prefix: str, suffix: str) -> Optional[str]:
    start = line.find(prefix)
    if start < 0:
        return None
    start += len(prefix)
    end = line.find(suffix, start)
    if end < 0:
        return None
    return line[start:end]


def _parse_candidates(text: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if "id='" not in line or "target_url=" not in line or "action_type=" not in line:
            continue
        ax_id = _extract_between(line, "id='", "' text='")
        desc = _extract_between(line, "text='", "' target_url='")
        target_url = _extract_between(line, "target_url='", "' action_type='")
        action_type = _extract_between(line, "action_type='", "'")
        if ax_id is None:
            continue
        candidates.append(
            {
                "ax_id": ax_id,
                "description": desc or "",
                "target_url": target_url if target_url not in {"None", "null", ""} else None,
                "action_type": action_type or "",
            }
        )
    return candidates


def _parse_selection(response_text: str) -> List[str]:
    try:
        data = json.loads(response_text)
    except Exception:
        return []
    out: List[str] = []
    for item in data.get("selection", []):
        for elem in item.get("elements", []) or []:
            if isinstance(elem, dict):
                elem_id = elem.get("element_id") or elem.get("ax_id") or elem.get("id")
            else:
                elem_id = elem
            if elem_id is not None:
                out.append(str(elem_id))
    return out


def _is_base_functional(text: str) -> bool:
    t = (text or "").lower()
    for kw in ("search", "find", "query", "keyword", "filter", "apply", "submit", "go"):
        if kw in t:
            return True
    return False


def _base_keep(candidate: Dict[str, Any], current_url: Optional[str]) -> bool:
    target = candidate.get("target_url")
    if target:
        if current_url and canonicalize_url(target) == canonicalize_url(current_url):
            return _is_base_functional(candidate.get("description") or "")
        return True
    return candidate.get("action_type") == "type" or _is_base_functional(candidate.get("description") or "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect LLM debug selection and filter effective actions.")
    parser.add_argument("--debug", default="outputs/llm_debug/llm_debug.jsonl")
    parser.add_argument("--entry-index", type=int, default=-1, help="Index into debug entries (default: last).")
    parser.add_argument("--current-url", default=None)
    parser.add_argument("--graph", default=None, help="Optional outward_graph.json to check seen URLs.")
    parser.add_argument("--phase", default="base")
    parser.add_argument("--output", default="outputs/llm_debug_action_filter.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.debug)
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not entries:
        raise SystemExit("No entries found in llm_debug.jsonl")
    entry = entries[args.entry_index]
    text = _extract_text(entry.get("messages") or [])
    candidates = _parse_candidates(text)
    selected_ids = _parse_selection(entry.get("response_text") or "")
    id_map = {c["ax_id"]: c for c in candidates}
    selected = [id_map[i] for i in selected_ids if i in id_map]

    seen_urls = set()
    if args.graph:
        graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
        for n in graph.get("nodes", []):
            seen_urls.add(canonicalize_url(n.get("url", "")))

    current_url = args.current_url
    summary: List[Dict[str, Any]] = []
    for cand in selected:
        target = cand.get("target_url")
        canon = canonicalize_url(target) if target else None
        base_keep = _base_keep(cand, current_url) if args.phase.lower().startswith("base") else True
        summary.append(
            {
                "ax_id": cand.get("ax_id"),
                "description": cand.get("description"),
                "action_type": cand.get("action_type"),
                "target_url": target,
                "base_keep": base_keep,
                "new_url": bool(target and (not current_url or canon != canonicalize_url(current_url))),
                "seen_url": bool(canon and canon in seen_urls),
            }
        )

    out = {
        "debug_entry_index": args.entry_index,
        "selected_ids": selected_ids,
        "selected_actions": summary,
    }
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
