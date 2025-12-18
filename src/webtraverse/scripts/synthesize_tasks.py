from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Iterable

from webtraverse.prompts import PromptManager
from webtraverse.llm.costs import estimate_cost

logger = logging.getLogger("webtraverse-synth")


def _load_graph(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_meta(node_dir: Path, node_id: int) -> Dict[str, Any]:
    meta_path = node_dir / f"node_{node_id}" / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_refer_templates(path: Optional[Path]) -> Dict[str, Any]:
    if not path:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Failed to load refer templates from %s", path)
        return {}


def _infer_site_type(root_url: str) -> Optional[str]:
    if not root_url:
        return None
    url = root_url.lower()
    if "shopping_admin" in url or ("admin" in url and "shop" in url):
        return "ShoppingAdmin"
    if "gitlab" in url:
        return "GitLab"
    if "reddit" in url:
        return "Reddit"
    if "map" in url:
        return "Map"
    if "shopping" in url or "shop" in url:
        return "Shopping"
    return None


def _select_insight_templates(site_type: Optional[str], refer_data: Dict[str, Any], k: int) -> Tuple[str, List[Dict[str, Any]]]:
    if not site_type or not refer_data:
        return "", []
    site_block = refer_data.get(site_type) or {}
    if not isinstance(site_block, dict):
        return "", []
    insights: List[Dict[str, Any]] = []
    for category, data in site_block.items():
        intents = data.get("intents") if isinstance(data, dict) else None
        if not intents:
            continue
        pool = [i.get("template") for i in intents if isinstance(i, dict) and i.get("template")]
        if not pool:
            continue
        sample_size = min(k, len(pool)) if k and k > 0 else len(pool)
        chosen = random.sample(pool, sample_size) if sample_size and sample_size < len(pool) else pool
        insights.append(
            {
                "category": category,
                "description": data.get("description", "") if isinstance(data, dict) else "",
                "intents": chosen,
            }
        )
    lines: List[str] = []
    for block in insights:
        desc = block.get("description", "")
        lines.append(f"{block['category']}: {desc}")
        for tmpl in block["intents"]:
            lines.append(f"- {tmpl}")
    return "\n".join(lines), insights


def _normalize_semantic(raw: Any, fallback: str) -> str:
    if isinstance(raw, dict):
        raw = raw.get("semantic", "")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("semantic"):
                raw = parsed["semantic"]
        except Exception:
            pass
    text = (raw or "").strip()
    if not text or "no action" in text.lower():
        return fallback
    return text


def _trim(text: str, limit: int) -> str:
    if limit and len(text) > limit:
        suffix = "...[truncated]"
        return text[: limit - len(suffix)] + suffix
    return text


def _save_tasks(tasks: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(t) for t in tasks), encoding="utf-8")


def _estimate_cost(model: str, pt: int, ct: int) -> Optional[float]:
    return estimate_cost(model, pt, ct)


def _adjacency(graph: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    adj: Dict[int, List[Dict[str, Any]]] = {}
    for e in graph.get("edges", []):
        adj.setdefault(e["from"], []).append(e)
    return adj


def _edge_map(graph: Dict[str, Any]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    return {(e["from"], e["to"]): e for e in graph.get("edges", [])}


def _path_to_root(
    node_id: int,
    parent: Dict[int, Optional[int]],
    edge_lookup: Dict[Tuple[int, int], Dict[str, Any]],
    max_len: Optional[int],
) -> List[Dict[str, Any]]:
    """
    Reconstruct path of edges from root to node_id using parent links. Optional max_len keeps deepest steps.
    """
    cur = node_id
    chain: List[Dict[str, Any]] = []
    while parent.get(cur) is not None:
        p = parent[cur]
        edge = edge_lookup.get((p, cur))
        if not edge:
            break
        chain.append(edge)
        cur = p
    chain.reverse()
    if max_len and len(chain) > max_len:
        chain = chain[-max_len:]
    return chain


def _sample_paths(adj: Dict[int, List[Dict[str, Any]]], start_nodes: List[int], max_len: int, num: int) -> List[List[Dict[str, Any]]]:
    paths = []
    for _ in range(num * 3):  # oversample
        cur = random.choice(start_nodes)
        path: List[Dict[str, Any]] = []
        for _ in range(max_len):
            edges = adj.get(cur, [])
            if not edges:
                break
            e = random.choice(edges)
            path.append(e)
            cur = e["to"]
        if path:
            paths.append(path)
        if len(paths) >= num:
            break
    return paths


def _sample_paths_by_depth(
    nodes: Dict[int, Dict[str, Any]],
    parent: Dict[int, Optional[int]],
    edge_lookup: Dict[Tuple[int, int], Dict[str, Any]],
    depths: Iterable[int],
    per_depth: int,
    max_len: Optional[int],
) -> List[List[Dict[str, Any]]]:
    """
    Sample root→leaf paths stratified by node depth.
    """
    paths: List[List[Dict[str, Any]]] = []
    for d in depths:
        candidates = [nid for nid, n in nodes.items() if n.get("depth") == d]
        random.shuffle(candidates)
        for nid in candidates[:per_depth]:
            path = _path_to_root(nid, parent, edge_lookup, max_len=max_len)
            if path:
                paths.append(path)
    return paths


def _build_prompt(
    pm: PromptManager,
    path: List[Dict[str, Any]],
    nodes: Dict[int, Dict[str, Any]],
    metas: Dict[int, Dict[str, Any]],
    difficulty: int,
    axtree_limit: int,
    insight_text: Optional[str],
) -> List[Dict[str, Any]]:
    builder = pm.get_builder("task_synthesis")
    start_url = nodes.get(path[0]["from"], {}).get("url", "")
    end_url = nodes.get(path[-1]["to"], {}).get("url", "")
    path_repr = []
    for e in path:
        child_node = nodes.get(e["to"], {})
        child_meta = metas.get(e["to"], {})
        parent_meta = metas.get(e["from"], {})
        meta = child_node.get("metadata", {})
        action_template = meta.get("action_template") or e.get("action")
        action_desc = child_meta.get("action_desc", "") or meta.get("action_desc", "")
        semantic = _normalize_semantic(e.get("semantic"), f"{action_template} on '{action_desc}'" if action_desc else action_template)
        path_repr.append(
            {
                "action_template": action_template,
                "action_desc": action_desc,
                "semantic": semantic,
                "source": {
                    "url": nodes.get(e["from"], {}).get("url", ""),
                    "axtree_excerpt": _trim(parent_meta.get("ax_tree_text", "") or "", axtree_limit),
                },
                "target": {
                    "url": child_node.get("url", ""),
                    "axtree_excerpt": _trim(child_meta.get("ax_tree_text", "") or "", axtree_limit),
                },
            }
        )
    return builder.build_messages(start_url, end_url, path_repr, difficulty, insight_templates=insight_text)


def synthesize(
    graph_path: Path,
    node_dir: Path,
    prompts_dir: Path,
    model: str | None,
    difficulty: int,
    num: int,
    axtree_limit: int,
    out_path: Path,
    mode: str,
    per_depth: int,
    depth_list: Optional[List[int]],
    max_len: Optional[int],
    site_type: Optional[str],
    refer_template: Optional[Path],
    insight_k: int,
) -> None:
    pm = PromptManager(prompts_dir=prompts_dir)
    graph = _load_graph(graph_path)
    nodes = {n["node_id"]: n for n in graph.get("nodes", [])}
    metas = {nid: _load_meta(node_dir, nid) for nid in nodes}
    parent = {nid: n.get("parent_id") for nid, n in nodes.items()}
    edge_lookup = _edge_map(graph)
    refer_data = _load_refer_templates(refer_template)
    site = site_type or _infer_site_type(graph.get("root_url", ""))
    insight_text, insight_struct = _select_insight_templates(site, refer_data, insight_k)

    if mode == "depth":
        available_depths = sorted({d for d in (n.get("depth") for n in nodes.values()) if isinstance(d, int) and d > 0})
        depths = depth_list or available_depths
        paths = _sample_paths_by_depth(
            nodes=nodes,
            parent=parent,
            edge_lookup=edge_lookup,
            depths=depths,
            per_depth=per_depth,
            max_len=max_len if max_len and max_len > 0 else None,
        )
    else:
        adj = _adjacency(graph)
        start_nodes = list(adj.keys())
        paths = _sample_paths(adj, start_nodes, max_len=difficulty, num=num)

    client = None
    usage_prompt = 0
    usage_completion = 0
    call_count = 0
    if model:
        try:
            from openai import OpenAI

            client = OpenAI()
            client.model = model
        except Exception as exc:  # pragma: no cover
            logger.warning("LLM init failed, fallback to dry-run: %s", exc)
    tasks: List[Dict[str, Any]] = []
    for p in paths:
        path_depth = len(p)
        messages = _build_prompt(pm, p, nodes, metas, path_depth, axtree_limit, insight_text if insight_text else None)
        if client:
            resp = client.chat.completions.create(
                model=client.model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            call_count += 1
            usage = getattr(resp, "usage", None)
            if usage:
                pt = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else 0)
                ct = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else 0)
                usage_prompt += int(pt or 0)
                usage_completion += int(ct or 0)
            content = resp.choices[0].message.content if resp.choices else ""
            try:
                payload = json.loads(content)
            except Exception:
                payload = {"instruction": content, "rationale": ""}
        else:
            payload = {"instruction": "", "rationale": "", "prompt_messages": messages}
        tasks.append(
            {
                "difficulty": path_depth,
                "path": p,
                "instruction": payload.get("instruction", "")
                or payload.get("high_level_instruction", "")
                or payload.get("High-Level Instruction", ""),
                "sub_instruction": payload.get("sub_instruction", "") or payload.get("Sub-Instruction", ""),
                "analysis": payload.get("analysis", "") or payload.get("rationale", ""),
                "start_url": nodes.get(p[0]["from"], {}).get("url", ""),
                "site_type": site,
                "insight_templates": insight_struct,
            }
        )
    _save_tasks(tasks, out_path)
    logger.info("Synthesized %d tasks to %s", len(tasks), out_path)
    if model and client:
        est = _estimate_cost(model, usage_prompt, usage_completion)
        logger.info(
            "Usage: calls=%d prompt_tokens=%d completion_tokens=%d estimated_cost=$%.4f",
            call_count,
            usage_prompt,
            usage_completion,
            est if est is not None else 0.0,
        )


def main():
    parser = argparse.ArgumentParser(description="Synthesize tasks from an annotated graph.")
    parser.add_argument("--graph", required=True, help="Annotated outward_graph.json")
    parser.add_argument("--node-dir", default=None, help="Node artifact directory (defaults to <graph_dir>/node_library)")
    parser.add_argument("--prompts-dir", default="src/webtraverse/prompts/templates", help="Prompt templates directory")
    parser.add_argument("--model", default=None, help="LLM model (OpenAI). If omitted, dry-run with prompt only.")
    parser.add_argument("--difficulty", type=int, default=2, help="Path length / difficulty level (random mode).")
    parser.add_argument("--num", type=int, default=10, help="Number of tasks to generate (random mode).")
    parser.add_argument("--output", default="outputs/tasks.jsonl", help="Output JSONL file")
    parser.add_argument("--axtree-limit", type=int, default=8000, help="Max characters of axtree excerpt to include per step.")
    parser.add_argument("--mode", choices=["random", "depth"], default="depth", help="Sampling mode for paths.")
    parser.add_argument("--per-depth", type=int, default=3, help="Number of paths to sample per depth (depth mode).")
    parser.add_argument("--depths", type=str, default=None, help="Comma-separated depths to sample (depth mode, defaults to all>0).")
    parser.add_argument("--max-len", type=int, default=0, help="Cap path length (0 to keep full depth).")
    parser.add_argument("--site-type", choices=["Shopping", "ShoppingAdmin", "GitLab", "Reddit", "Map"], default=None, help="Site type to pick insight templates.")
    parser.add_argument("--refer-template", default="refer_template.json", help="Path to refer_template.json for insight templates.")
    parser.add_argument("--insight-k", type=int, default=3, help="Max intents to sample per sub-template.")
    args = parser.parse_args()

    node_dir = Path(args.node_dir) if args.node_dir else Path(args.graph).parent / "node_library"
    depth_list = None
    if args.depths:
        try:
            depth_list = [int(d.strip()) for d in args.depths.split(",") if d.strip()]
        except ValueError:
            depth_list = None

    synthesize(
        graph_path=Path(args.graph),
        node_dir=node_dir,
        prompts_dir=Path(args.prompts_dir),
        model=args.model,
        difficulty=args.difficulty,
        num=args.num,
        axtree_limit=args.axtree_limit,
        out_path=Path(args.output),
        mode=args.mode,
        per_depth=args.per_depth,
        depth_list=depth_list,
        max_len=args.max_len if args.max_len > 0 else None,
        site_type=args.site_type,
        refer_template=Path(args.refer_template) if args.refer_template else None,
        insight_k=args.insight_k,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
