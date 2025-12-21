from __future__ import annotations

import re
from typing import List


def format_ax_tree(nodes: List[dict], max_lines: int | None = None) -> str:
    """
    Render a compact accessibility tree summary. If max_lines is None, keep all nodes.
    """
    lines = []
    iterable = nodes if max_lines is None else nodes[:max_lines]
    for n in iterable:
        role = (n.get("role") or "").lower()
        name = n.get("name") or ""
        if not role or role in {"generic", "none"}:
            continue
        if not name and role == "text":
            continue
        lines.append(f"[{n.get('id')}] {n.get('role')} '{name}'")
    return "\n".join(lines)


def strip_bbox_from_ax_tree(text: str) -> str:
    """
    Remove bbox annotations from AXTree text (keep node ids for actions).
    """
    return re.sub(r"\s*bbox=\[[^\]]*\]", "", text or "")


def strip_url_from_ax_tree(text: str) -> str:
    """
    Remove inline url annotations from AXTree text lines.
    """
    if not text:
        return text
    lines = []
    for line in text.splitlines():
        lines.append(re.sub(r"\s+url:\s+\S+", "", line))
    return "\n".join(lines)


def normalize_axtree_for_hash(text: str) -> str:
    """
    Normalize AXTree text for hashing by removing volatile ids/bbox.
    """
    cleaned = strip_bbox_from_ax_tree(text or "")
    # Drop per-run node ids like "[1234]" while keeping indentation.
    cleaned = re.sub(r"(?m)^(\s*)\[\d+\]\s+", r"\1", cleaned)
    return cleaned
