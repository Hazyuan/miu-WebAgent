from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from .accessibility import format_ax_tree, strip_bbox_from_ax_tree


@dataclass
class Observation:
    """
    Normalized observation returned by drivers.
    """

    url: str
    html: str
    ax_nodes: Optional[List[dict]] = None
    ax_tree_text: Optional[str] = None
    extra_props: Optional[dict] = None
    axtree_object: Optional[dict] = None
    storage_state: Optional[Any] = None

    @classmethod
    def build(
        cls,
        url: str,
        html: str,
        ax_nodes: Optional[List[dict]] = None,
        ax_tree_text: Optional[str] = None,
        extra_props: Optional[dict] = None,
        axtree_object: Optional[dict] = None,
        storage_state: Optional[Any] = None,
    ) -> "Observation":
        """
        Normalize observation fields across drivers.
        """
        resolved_ax_text = ax_tree_text
        if resolved_ax_text is None and ax_nodes:
            resolved_ax_text = format_ax_tree(ax_nodes)
        if resolved_ax_text:
            resolved_ax_text = strip_bbox_from_ax_tree(resolved_ax_text)
        return cls(
            url=str(url or ""),
            html=html or "",
            ax_nodes=ax_nodes,
            ax_tree_text=resolved_ax_text,
            extra_props=extra_props,
            axtree_object=axtree_object,
            storage_state=storage_state,
        )
