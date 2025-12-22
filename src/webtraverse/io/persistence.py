from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

logger = logging.getLogger(__name__)


class NodeArtifactWriter:
    """
    Save node-level artifacts (meta + html) for offline inspection.
    """

    def __init__(self, node_output_dir: Path | None):
        self.node_output_dir = node_output_dir

    def persist_node(self, node_id: int, meta, obs) -> None:
        if not self.node_output_dir:
            return
        node_dir = self.node_output_dir / f"node_{node_id}"
        try:
            node_dir.mkdir(parents=True, exist_ok=True)
            meta_dict = asdict(meta)
            if getattr(obs, "ax_tree_text", None):
                meta_dict["ax_tree_text"] = obs.ax_tree_text
            if getattr(obs, "ax_nodes", None):
                meta_dict["ax_nodes"] = getattr(obs, "ax_nodes")
            (node_dir / "meta.json").write_text(
                json.dumps(meta_dict, indent=2),
                encoding="utf-8",
            )
            (node_dir / "page.html").write_text(getattr(obs, "html", "") or "", encoding="utf-8")
        except Exception as exc:  # pragma: no cover - best effort logging
            logger.warning("Failed to persist node %d: %s", node_id, exc)
