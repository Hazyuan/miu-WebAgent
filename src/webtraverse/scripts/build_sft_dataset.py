from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from webtraverse.core import format_ax_tree

logger = logging.getLogger("webtraverse-sft")


def _load_graph(graph_path: Path) -> Tuple[Dict[int, dict], Dict[Tuple[int, int], dict], str]:
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = {n["node_id"]: n for n in data.get("nodes", [])}
    edge_map = {(e["from"], e["to"]): e for e in data.get("edges", [])}
    return nodes, edge_map, data.get("root_url", "")


def _load_task_file(tasks_path: Path) -> List[dict]:
    tasks: List[dict] = []
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            tasks.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("Skip malformed task line: %s", line[:80])
    return tasks


def _load_meta(node_dir: Path, node_id: int) -> dict:
    meta_path = node_dir / f"node_{node_id}" / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - best effort
        logger.warning("Failed to read meta for node %s: %s", node_id, exc)
        return {}


def _build_axtree(meta: dict) -> str:
    if meta.get("ax_tree_text"):
        return meta["ax_tree_text"]
    if meta.get("ax_nodes"):
        try:
            return format_ax_tree(meta["ax_nodes"])
        except Exception:  # pragma: no cover - best effort
            return ""
    return ""


def _parse_semantic(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("semantic"):
                return parsed["semantic"]
        except Exception:
            pass
        return raw
    if isinstance(raw, dict):
        return raw.get("semantic", "") or ""
    return ""


def _trim_text(text: str, limit: int) -> str:
    if limit and len(text) > limit:
        suffix = "...[truncated]"
        return text[: limit - len(suffix)] + suffix
    return text


def _build_history(actions: List[str], semantics: List[str]) -> str:
    lines = []
    for idx, (a, s) in enumerate(zip(actions, semantics), start=1):
        line = f"{idx}. action={a}"
        if s:
            line += f" | note={s}"
        lines.append(line)
    return "\n".join(lines) if lines else "None"


def _build_thought(instruction: str, semantic: str, action_desc: str, action_template: str) -> str:
    if semantic:
        return semantic
    if action_desc:
        return f"To accomplish '{instruction}', interact with '{action_desc}'."
    return f"To accomplish '{instruction}', execute {action_template}."


def _build_messages(
    instruction: str,
    url: str,
    axtree: str,
    history: str,
    thought: str,
    action: str,
) -> Tuple[List[dict], List[dict]]:
    system_text = (
        "You are a web navigation agent. Given the goal, current page accessibility tree, and past actions, "
        "decide the single next action to progress the task. "
        "Return a JSON string with keys 'thought' and 'action'. Use the provided action templates directly."
    )
    user_parts = [
        f"# Goal\n{instruction}",
        f"# Current URL\n{url}",
        f"# Action history\n{history}",
        f"# Accessibility tree\n{axtree}",
    ]
    prompt = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": [{"type": "text", "text": "\n\n".join(user_parts)}]},
    ]
    completion = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": json.dumps({"thought": thought, "action": action})}],
        }
    ]
    return prompt, completion


def build_sft_samples(
    graph_path: Path,
    node_dir: Path,
    tasks_path: Path,
    output_path: Path,
    max_history: int,
    axtree_limit: int,
) -> None:
    nodes, edge_map, root_url = _load_graph(graph_path)
    tasks = _load_task_file(tasks_path)
    meta_cache: Dict[int, dict] = {}

    samples: List[dict] = []

    for task_id, task in enumerate(tasks):
        instruction = task.get("instruction") or task.get("goal") or ""
        path = task.get("path") or []
        history_actions: List[str] = []
        history_sem: List[str] = []
        for step_idx, step in enumerate(path):
            src = step.get("from")
            dst = step.get("to")
            if src not in nodes or dst not in nodes:
                logger.warning("Skip step %s->%s (missing nodes)", src, dst)
                continue
            edge = edge_map.get((src, dst), step)
            action_template = edge.get("action") or edge.get("action_template") or ""

            src_meta = meta_cache.setdefault(src, _load_meta(node_dir, src))
            dst_meta = meta_cache.setdefault(dst, _load_meta(node_dir, dst))
            axtree = _build_axtree(src_meta)
            axtree = _trim_text(axtree, axtree_limit)

            semantic = _parse_semantic(edge.get("semantic"))
            action_desc = dst_meta.get("action_desc", "") or edge.get("action_desc", "")
            thought = _build_thought(instruction, semantic, action_desc, action_template)

            hist_actions_slice = history_actions[-max_history:] if max_history > 0 else history_actions
            hist_sem_slice = history_sem[-max_history:] if max_history > 0 else history_sem
            history_block = _build_history(hist_actions_slice, hist_sem_slice)

            prompt, completion = _build_messages(
                instruction=instruction,
                url=nodes[src]["url"],
                axtree=axtree,
                history=history_block,
                thought=thought,
                action=action_template,
            )

            sample = {
                "prompt": prompt,
                "completion": completion,
                "messages": prompt + completion,
                "meta": {
                    "task_id": task_id,
                    "step_idx": step_idx,
                    "from_node": src,
                    "to_node": dst,
                    "action": action_template,
                    "action_desc": action_desc,
                    "semantic": semantic,
                    "instruction": instruction,
                    "source_url": nodes[src]["url"],
                    "target_url": nodes[dst]["url"],
                    "graph_root": root_url,
                    "graph_path": str(graph_path),
                    "node_dir": str(node_dir),
                },
            }
            samples.append(sample)

            history_actions.append(action_template)
            history_sem.append(thought)

    if not samples:
        logger.warning("No samples generated from %s", tasks_path)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False))
            f.write("\n")
    logger.info("Wrote %d SFT samples to %s", len(samples), output_path)


def infer_node_dir(graph_path: Path, node_dir: Path | None) -> Path:
    if node_dir:
        return node_dir
    candidate = graph_path.parent / "node_library"
    return candidate


def main():
    parser = argparse.ArgumentParser(description="Convert WebTraverse graph + tasks into SFT-style step data.")
    parser.add_argument("--graph", required=True, help="Path to outward_graph.json")
    parser.add_argument("--tasks", required=True, help="JSONL tasks synthesized from the graph.")
    parser.add_argument("--node-dir", default=None, help="Node artifact directory (defaults to <graph_dir>/node_library).")
    parser.add_argument("--output", required=True, help="Output JSONL path for SFT samples.")
    parser.add_argument("--max-history", type=int, default=4, help="How many previous actions to include.")
    parser.add_argument("--axtree-limit", type=int, default=12000, help="Max characters of accessibility tree to keep.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    graph_path = Path(args.graph)
    tasks_path = Path(args.tasks)
    node_dir = infer_node_dir(graph_path, Path(args.node_dir) if args.node_dir else None)
    output_path = Path(args.output)

    build_sft_samples(
        graph_path=graph_path,
        node_dir=node_dir,
        tasks_path=tasks_path,
        output_path=output_path,
        max_history=args.max_history,
        axtree_limit=args.axtree_limit,
    )


if __name__ == "__main__":
    main()
