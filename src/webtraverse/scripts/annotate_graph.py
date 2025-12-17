from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from webtraverse.annotation import AnnotationPipeline
from webtraverse.prompts import PromptManager

logger = logging.getLogger("webtraverse-annotate")


def _load_graph(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_graph(graph: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, indent=2), encoding="utf-8")


def _load_node_meta(node_dir: Path, node_id: int) -> Dict[str, Any]:
    meta_path = node_dir / f"node_{node_id}" / "meta.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _merge_page_tasks(meta: Dict[str, Any], payload: Any) -> None:
    """
    Merge page_tasks output into meta: expect key_actions + page_qa.
    """
    if not payload:
        return
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            payload = {}
    if isinstance(payload, dict):
        if payload.get("key_actions") is not None:
            meta["key_actions"] = payload.get("key_actions", [])
        if payload.get("page_qa") is not None:
            meta["page_qa"] = payload.get("page_qa", [])


def _save_node_meta(node_dir: Path, node_id: int, meta: Dict[str, Any]) -> None:
    meta_path = node_dir / f"node_{node_id}" / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_node_dom(node_dir: Path, node_id: int) -> str:
    html_path = node_dir / f"node_{node_id}" / "page.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return ""


def _normalize_semantic(text: Any, fallback: str) -> str:
    """
    Normalize LLM response (could be JSON string/dict/plain). Apply fallback when response is empty or generic.
    """
    val = ""
    if isinstance(text, dict):
        val = text.get("semantic") or ""
    elif isinstance(text, str):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("semantic"):
                val = parsed["semantic"]
            else:
                val = text
        except Exception:
            val = text
    val = (val or "").strip()
    if not val or "no action" in val.lower():
        return fallback
    return val


def _ax_nodes_to_text(ax_nodes: List[Dict[str, Any]]) -> str:
    lines = []
    for n in ax_nodes:
        lines.append(f"[{n.get('id')}] {n.get('role')} '{n.get('name')}'")
    return "\n".join(lines)


def run_annotation(graph_path: Path, node_dir: Path, annotator: AnnotationPipeline) -> None:
    graph = _load_graph(graph_path)
    nodes = {n["node_id"]: n for n in graph.get("nodes", [])}
    # annotate nodes
    for node_id, node in nodes.items():
        meta = _load_node_meta(node_dir, node_id)
        axtree_text = meta.get("ax_tree_text") or (_ax_nodes_to_text(meta.get("ax_nodes", [])) if meta.get("ax_nodes") else "")
        dom = _load_node_dom(node_dir, node_id)
        try:
            qa_meta = annotator.annotate_node(node | meta, axtree=axtree_text, dom=dom)
            if isinstance(qa_meta, dict):
                _merge_page_tasks(meta, qa_meta.get("page_tasks"))
                if qa_meta.get("qa") is not None:
                    meta["qa"] = qa_meta.get("qa")
            node.setdefault("metadata", {}).update(meta)
            _save_node_meta(node_dir, node_id, meta)
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Annotate node %s failed: %s", node_id, exc)
    # annotate edges using child metadata for action_template
    for edge in graph.get("edges", []):
        child_id = edge.get("to")
        child_meta = _load_node_meta(node_dir, child_id)
        action_template = child_meta.get("action_template") or edge.get("action") or ""
        action_desc = child_meta.get("action_desc", "") or edge.get("action_desc", "")
        payload = {
            "url": nodes.get(edge.get("from"), {}).get("url", ""),
            "action_desc": action_desc,
            "target_url": child_meta.get("target_url", ""),
            "action_template": action_template,
        }
        try:
            sem = annotator.annotate_edge(edge, payload)
            raw_semantic = sem.get("semantic") if isinstance(sem, dict) else ""
            fallback_sem = f"{action_template} on '{action_desc}'" if action_desc else action_template
            edge["semantic"] = _normalize_semantic(raw_semantic, fallback_sem)
        except Exception as exc:
            logger.warning("Annotate edge %s->%s failed: %s", edge.get("from"), child_id, exc)
    _save_graph(graph, graph_path)
    if annotator:
        logger.info(
            "Annotation usage: calls=%s prompt_tokens=%s completion_tokens=%s",
            annotator.call_count,
            annotator.total_prompt_tokens,
            annotator.total_completion_tokens,
        )
        est = _estimate_cost(
            annotator.llm_client.model if annotator and annotator.llm_client else None,
            annotator.total_prompt_tokens,
            annotator.total_completion_tokens,
        )
        if est is not None:
            logger.info("Estimated cost: $%.4f", est)


def _estimate_cost(model: str | None, pt: int, ct: int) -> Optional[float]:
    if not model:
        return None
    # price per 1k tokens; defaults to gpt-4o-mini if not matched
    pricing = {
        "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
        "gpt-4o": {"prompt": 0.005, "completion": 0.015},
    }
    key = model
    if key not in pricing:
        # fallback to mini pricing
        key = "gpt-4o-mini"
    rate = pricing[key]
    return (pt / 1000) * rate["prompt"] + (ct / 1000) * rate["completion"]


def build_annotator(prompts_dir: Path, model: str | None) -> AnnotationPipeline:
    pm = PromptManager(prompts_dir=prompts_dir)
    client = None
    if model:
        try:
            from openai import OpenAI

            client = OpenAI()
            client.model = model
            logger.info("Annotation LLM client initialized with model=%s", client.model)
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to init OpenAI client, fallback to dry-run: %s", exc)
    return AnnotationPipeline(pm, llm_client=client)


def main():
    parser = argparse.ArgumentParser(description="Annotate graph nodes/edges with QA and action semantics.")
    parser.add_argument("--graph", required=True, help="Path to outward_graph.json")
    parser.add_argument("--node-dir", required=True, help="Path to node_library directory")
    parser.add_argument("--prompts-dir", default="src/webtraverse/prompts/templates", help="Prompt templates directory")
    parser.add_argument("--model", default=None, help="LLM model for annotation (OpenAI client). If omitted, dry-run.")
    args = parser.parse_args()

    annotator = build_annotator(Path(args.prompts_dir), args.model)
    run_annotation(Path(args.graph), Path(args.node_dir), annotator)
    logger.info("Annotation finished.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
