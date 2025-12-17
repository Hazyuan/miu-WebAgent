from __future__ import annotations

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
