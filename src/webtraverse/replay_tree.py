from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from .dedup import Deduper, canonicalize_url
from .elements import Interaction, extract_interactions, fingerprint_dom

logger = logging.getLogger(__name__)


@dataclass
class GraphNode:
    node_id: int
    url: str
    dom_hash: str
    depth: int
    parent_id: Optional[int] = None
    action_from_parent: Optional[str] = None
    storage_state: Optional[Any] = None
    trace: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReplayGraph:
    def __init__(self, root_url: str):
        self.root_url = root_url
        self.nodes: Dict[int, GraphNode] = {}
        self.edges: List[Dict[str, Any]] = []
        self._next_id = 0

    def add_node(
        self,
        url: str,
        dom_hash: str,
        depth: int,
        parent_id: Optional[int],
        action_from_parent: Optional[str],
        storage_state: Optional[Any],
        trace: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        node_id = self._next_id
        self._next_id += 1
        node = GraphNode(
            node_id=node_id,
            url=url,
            dom_hash=dom_hash,
            depth=depth,
            parent_id=parent_id,
            action_from_parent=action_from_parent,
            storage_state=storage_state,
            trace=trace,
            metadata=metadata or {},
        )
        self.nodes[node_id] = node
        if parent_id is not None:
            self.edges.append(
                {
                    "from": parent_id,
                    "to": node_id,
                    "action": action_from_parent,
                }
            )
        return node_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_url": self.root_url,
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": self.edges,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class ReplayTreeExplorer:
    """
    Orchestrates outward exploration and builds a replay graph.
    """

    def __init__(
        self,
        driver,
        policy,
        deduper: Optional[Deduper] = None,
        dedup_mode: str = "dom",
        max_depth: int = 2,
        max_nodes: int = 64,
        per_page: int = 6,
        node_output_dir: Optional[Path] = None,
    ):
        self.driver = driver
        self.policy = policy
        self.deduper = deduper or Deduper(dedup_mode=dedup_mode)
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.per_page = per_page
        self.node_output_dir = node_output_dir

    def explore(self, base_url: str) -> ReplayGraph:
        logger.info("Starting exploration from base_url=%s max_depth=%d max_nodes=%d per_page=%d", base_url, self.max_depth, self.max_nodes, self.per_page)
        allowed_host = urlparse(base_url).netloc
        graph = ReplayGraph(root_url=base_url)
        root_obs = self.driver.reset(base_url)
        logger.info("Reset done url=%s", root_obs.url)
        logger.info("Root HTML length: %d", len(root_obs.html or ""))
        root_dom = fingerprint_dom(root_obs.html)
        self.deduper.mark(base_url, root_dom)
        root_id = graph.add_node(
            url=canonicalize_url(root_obs.url),
            dom_hash=root_dom,
            depth=0,
            parent_id=None,
            action_from_parent=None,
            storage_state=root_obs.storage_state,
            trace=[],
            metadata={"ax_nodes_count": len(root_obs.ax_nodes or [])},
        )
        self._persist_node_obs(root_id, root_obs, graph)

        frontier = deque([root_id])
        while frontier and len(graph.nodes) < self.max_nodes:
            node_id = frontier.popleft()
            node = graph.nodes[node_id]
            if node.depth >= self.max_depth:
                continue

            page_obs = self.driver.restore(node.url, node.storage_state)
            logger.info("Exploring node_id=%d depth=%d url=%s", node.node_id, node.depth, node.url)
            logger.info("Page HTML length: %d", len(page_obs.html or ""))
            interactions = extract_interactions(
                page_obs.html,
                base_url=node.url,
                max_candidates=self.per_page * 3,
                ax_nodes=page_obs.ax_nodes,
            )
            logger.info("Found %d interactions (top %d)", len(interactions), self.per_page * 3)
            if len(interactions) == 0:
                debug_dir = Path("outputs/debug_html")
                debug_dir.mkdir(parents=True, exist_ok=True)
                debug_path = debug_dir / f"node_{node.node_id}.html"
                try:
                    debug_path.write_text(page_obs.html or "", encoding="utf-8")
                    logger.info("Saved debug HTML to %s", debug_path)
                except Exception as exc:
                    logger.warning("Failed to write debug HTML for node %d: %s", node.node_id, exc)
            ranked = self.policy.rank(page_summary=node.url, interactions=interactions)

            taken = 0
            for interaction in ranked:
                if taken >= self.per_page:
                    break
                target_host = urlparse(interaction.target_url or "").netloc if interaction.target_url else allowed_host
                if target_host and allowed_host and target_host != allowed_host:
                    logger.info("    Skipping external target host=%s (base_host=%s)", target_host, allowed_host)
                    continue
                logger.info("  Action %d/%d: %s -> %s", taken + 1, self.per_page, interaction.description, interaction.target_url)
                next_obs = self.driver.act(interaction, text_value=interaction.text_hint)
                logger.info("    Visited url=%s", next_obs.url)
                next_dom = fingerprint_dom(next_obs.html)
                if self.deduper.should_skip(next_obs.url, next_dom):
                    logger.info("    Skipping (dedup) url=%s", next_obs.url)
                    continue
                self.deduper.mark(next_obs.url, next_dom)
                child_trace = node.trace + [interaction.description]
                action_label = interaction.ax_id or interaction.selector or interaction.description
                edge_label = f"{interaction.action_type}:{action_label}"
                child_id = graph.add_node(
                    url=canonicalize_url(next_obs.url),
                    dom_hash=next_dom,
                    depth=node.depth + 1,
                    parent_id=node.node_id,
                    action_from_parent=edge_label,
                    storage_state=next_obs.storage_state,
                    trace=child_trace,
                    metadata={
                        "selector": interaction.selector,
                        "action_type": interaction.action_type,
                        "target_url": interaction.target_url,
                        "ax_id": interaction.ax_id,
                        "action_desc": interaction.description,
                        "ax_nodes_count": len(next_obs.ax_nodes or []),
                    },
                )
                self._persist_node_obs(child_id, next_obs, graph)
                frontier.append(child_id)
                taken += 1

            # reset to current node before exploring the next sibling branch
            self.driver.restore(node.url, node.storage_state)

        logger.info("Finished exploration: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
        if hasattr(self.policy, "call_count"):
            prompt_tokens = getattr(self.policy, "total_prompt_tokens", 0)
            completion_tokens = getattr(self.policy, "total_completion_tokens", 0)
            logger.info(
                "LLM policy stats: calls=%s prompt_tokens=%s completion_tokens=%s",
                getattr(self.policy, "call_count", "N/A"),
                prompt_tokens,
                completion_tokens,
            )
        self.driver.close()
        return graph

    def _persist_node_obs(self, node_id: int, obs, graph: ReplayGraph) -> None:
        """
        Save node-level artifacts (meta + html) for offline inspection.
        """
        if not self.node_output_dir:
            return
        node_dir = self.node_output_dir / f"node_{node_id}"
        try:
            node_dir.mkdir(parents=True, exist_ok=True)
            meta = graph.nodes[node_id]
            meta_dict = asdict(meta)
            if getattr(obs, "ax_nodes", None):
                meta_dict["ax_nodes"] = obs.ax_nodes
            (node_dir / "meta.json").write_text(
                json.dumps(meta_dict, indent=2),
                encoding="utf-8",
            )
            (node_dir / "page.html").write_text(obs.html or "", encoding="utf-8")
        except Exception as exc:  # pragma: no cover - best effort logging
            logger.warning("Failed to persist node %d: %s", node_id, exc)
