from __future__ import annotations

import logging
from collections import deque, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from ..core import Deduper, ReplayGraph, canonicalize_url, fingerprint_dom
from ..core.models import ActionSpec
from ..extractors import Interaction, extract_interactions, extract_webarena_actions
from ..io import NodeArtifactWriter
from .annotate import AnnotationPipeline

logger = logging.getLogger(__name__)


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
        annotator: Optional[AnnotationPipeline] = None,
        require_ax_id: bool = False,
    ):
        self.driver = driver
        self.policy = policy
        self.deduper = deduper or Deduper(dedup_mode=dedup_mode)
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.per_page = per_page
        self.node_output_dir = node_output_dir
        self.annotator = annotator
        self.require_ax_id = require_ax_id
        self._artifact_writer = NodeArtifactWriter(node_output_dir)
        self.visit_counts = defaultdict(int)
        self.explored_hashes: set[tuple[str, str]] = set()
        self.unclickable_hashes: set[tuple[str, str]] = set()
        base_dir = node_output_dir.parent if isinstance(node_output_dir, Path) else Path("outputs")
        self.selection_state_path = base_dir / "selection_state.json"
        self._load_selection_state()

    def explore(self, base_url: str) -> ReplayGraph:
        logger.info("Starting exploration from base_url=%s max_depth=%d max_nodes=%d per_page=%d", base_url, self.max_depth, self.max_nodes, self.per_page)
        allowed_host = urlparse(base_url).netloc
        graph = ReplayGraph(root_url=base_url)
        root_obs = self.driver.reset(base_url)
        self.visit_counts[canonicalize_url(root_obs.url)] += 1
        logger.info("Reset done url=%s", root_obs.url)
        logger.info("Root HTML length: %d", len(root_obs.html or ""))
        root_dom = self._fingerprint_obs(root_obs)
        self.deduper.mark(base_url, root_dom)
        root_id = graph.add_node(
            url=canonicalize_url(root_obs.url),
            dom_hash=root_dom,
            depth=0,
            parent_id=None,
            action_from_parent=None,
            storage_state=root_obs.storage_state,
            trace=[],
            metadata={
                "ax_nodes_count": len(getattr(root_obs, "ax_nodes", []) or []),
                "valid_actions": [],
                "qa": [],
            },
        )
        if self.annotator:
            try:
                node_payload = {"url": graph.nodes[root_id].url, **graph.nodes[root_id].metadata}
                qa_meta = self.annotator.annotate_node(
                    node_payload,
                    axtree=str(getattr(root_obs, "axtree_object", "") or getattr(root_obs, "ax_tree_text", "") or ""),
                    dom=root_obs.html or "",
                )
                graph.nodes[root_id].metadata.update(qa_meta)
            except Exception as exc:
                logger.warning("Annotation failed for root node: %s", exc)
        self._artifact_writer.persist_node(root_id, graph.nodes[root_id], root_obs)

        frontier = deque([root_id])
        while frontier and len(graph.nodes) < self.max_nodes:
            node_id = frontier.popleft()
            node = graph.nodes[node_id]
            if node.depth >= self.max_depth:
                continue

            page_obs = self.driver.restore(node.url, node.storage_state)
            self.visit_counts[canonicalize_url(page_obs.url)] += 1
            logger.info("Exploring node_id=%d depth=%d url=%s", node.node_id, node.depth, node.url)
            logger.info("Page HTML length: %d", len(page_obs.html or ""))

            interactions = self._collect_interactions(node, page_obs)
            if len(interactions) == 0:
                self._dump_debug_html(node, page_obs)
                continue

            ranked = self._rank_and_sample(node, interactions, getattr(page_obs, "ax_tree_text", None))

            taken = 0
            for interaction in ranked:
                if taken >= self.per_page:
                    break
                child_id = self._execute_and_record(graph, node, interaction, allowed_host)
                if child_id is not None:
                    frontier.append(child_id)
                    taken += 1

            # reset to current node before exploring the next sibling branch
            self.driver.restore(node.url, node.storage_state)

        logger.info("Finished exploration: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
        self._save_selection_state()
        if hasattr(self.policy, "call_count"):
            prompt_tokens = getattr(self.policy, "total_prompt_tokens", 0)
            completion_tokens = getattr(self.policy, "total_completion_tokens", 0)
            cost = self._estimate_cost(getattr(self.policy, "model", ""), prompt_tokens, completion_tokens)
            logger.info(
                "LLM policy stats: calls=%s \033[36mprompt_tokens=%s completion_tokens=%s\033[0m \033[35mest_cost=$%.4f\033[0m",
                getattr(self.policy, "call_count", "N/A"),
                prompt_tokens,
                completion_tokens,
                cost,
            )
        self.driver.close()
        return graph

    def _mark_unclickable(self, url: str, interaction: Interaction):
        spec = ActionSpec.from_interaction(interaction)
        h = (canonicalize_url(url), spec.to_edge_label())
        self.unclickable_hashes.add(h)

    def _mark_explored(self, url: str, spec: ActionSpec):
        h = (canonicalize_url(url), spec.to_edge_label())
        self.explored_hashes.add(h)

    def _collect_interactions(self, node, page_obs) -> List[Interaction]:
        extra_props = getattr(page_obs, "extra_props", None)
        use_webarena_props = False
        if extra_props:
            try:
                # detect BrowserGym-style props (clickable/bid/bbox)
                for v in extra_props.values():
                    if isinstance(v, dict) and (
                        "clickable" in v
                        or "bid" in v
                        or "bbox" in v
                        or "set_of_marks" in v
                        or "visibility" in v
                    ):
                        use_webarena_props = True
                        break
            except Exception:
                use_webarena_props = False

        if use_webarena_props:
            interactions = extract_webarena_actions(extra_props, base_url=node.url)
            interactions = interactions or []
            logger.info("Found %d actions from extra properties", len(interactions))
            self._update_node_valid_actions(node.node_id, interactions)
            nav_before = len(interactions)
            interactions = [i for i in interactions if i.target_url]
            logger.info("Filtered to navigational actions: %d -> %d", nav_before, len(interactions))
        else:
            interactions = extract_interactions(
                page_obs.html,
                base_url=node.url,
                max_candidates=self.per_page * 3,
                ax_nodes=getattr(page_obs, "ax_nodes", None),
            )
            interactions = interactions or []
            if self.require_ax_id:
                ax_nodes = getattr(page_obs, "ax_nodes", None)
                if ax_nodes:
                    before = len(interactions)
                    interactions = [i for i in interactions if i.ax_id]
                    logger.info("Filtered interactions by ax_id: %d -> %d", before, len(interactions))
                else:
                    logger.warning("AX nodes missing; skip ax_id filter to avoid dropping all interactions.")
        logger.info("Found %d interactions (top %d)", len(interactions), self.per_page * 3)
        return interactions

    def _update_node_valid_actions(self, node_id: int, interactions: List[Interaction]):
        # placeholder for future metadata persistence; currently no-op
        return

    def _rank_and_sample(
        self,
        node,
        interactions: List[Interaction],
        axtree_text: Optional[str] = None,
    ) -> List[Interaction]:
        selection_context = {
            "unclickable_hashes": list(self.unclickable_hashes),
            "explored_hashes": list(self.explored_hashes),
            "visit_counts": self.visit_counts,
            "node_trace": node.trace,
        }
        if axtree_text:
            selection_context["axtree_text"] = axtree_text
        ranked = self.policy.rank(
            page_summary=node.url,
            interactions=interactions,
            page_url=node.url,
            selection_context=selection_context,
        )
        # record category info if available
        categories = getattr(self.policy, "last_categories", None)
        if categories:
            try:
                node.metadata["llm_categories"] = {int(k): str(v) for k, v in categories.items()}
            except Exception:
                pass
        return ranked

    def _execute_and_record(self, graph: ReplayGraph, node, interaction: Interaction, allowed_host: str) -> Optional[int]:
        if self.require_ax_id and not interaction.ax_id:
            return None
        target_host = urlparse(interaction.target_url or "").netloc if interaction.target_url else allowed_host
        if target_host and allowed_host and target_host != allowed_host:
            logger.info("    Skipping external target host=%s (base_host=%s)", target_host, allowed_host)
            return None

        spec = ActionSpec.from_interaction(interaction)
        logger.info("  Action: %s -> %s", spec.raw_description, spec.target_url)
        next_obs = self.driver.act(interaction, text_value=interaction.text_hint)
        logger.info("    Visited url=%s", next_obs.url)
        visited_host = urlparse(next_obs.url or "").netloc
        if visited_host and allowed_host and visited_host != allowed_host:
            logger.info("    Skipping external visited host=%s (base_host=%s)", visited_host, allowed_host)
            self._mark_unclickable(node.url, interaction)
            return None
        next_dom = self._fingerprint_obs(next_obs)
        if self.deduper.should_skip(next_obs.url, next_dom):
            logger.info("    Skipping (dedup) url=%s", next_obs.url)
            self._mark_unclickable(node.url, interaction)
            return None
        self.deduper.mark(next_obs.url, next_dom)
        child_trace = node.trace + [spec.raw_description or spec.label]
        action_template = spec.to_template()
        edge_label = spec.to_edge_label()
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
                "action_type": spec.action_type,
                "target_url": spec.target_url,
                "ax_id": spec.ax_id,
                "action_desc": spec.raw_description,
                "action_template": action_template,
                "ax_nodes_count": len(getattr(next_obs, "ax_nodes", []) or []),
                "qa": [],
            },
        )
        if self.annotator:
            self._annotate_child(graph, child_id, node, interaction, next_obs, action_template)

        # enrich edge metadata with original text/selector
        try:
            edge = graph.edges[-1]
            edge.update(
                {
                    "action_text": spec.raw_description,
                    "ax_id": spec.ax_id,
                    "selector": interaction.selector,
                    "target_url": spec.target_url,
                }
            )
        except Exception:
            pass

        self._artifact_writer.persist_node(child_id, graph.nodes[child_id], next_obs)
        self._mark_explored(node.url, spec)
        return child_id

    def _annotate_child(self, graph: ReplayGraph, child_id: int, node, interaction: Interaction, next_obs, action_template: str):
        try:
            node_payload = {"url": graph.nodes[child_id].url, **graph.nodes[child_id].metadata}
            qa_meta = self.annotator.annotate_node(
                node_payload,
                axtree=str(getattr(next_obs, "axtree_object", "") or getattr(next_obs, "ax_tree_text", "") or ""),
                dom=next_obs.html or "",
            )
            graph.nodes[child_id].metadata.update(qa_meta)
        except Exception as exc:
            logger.warning("Annotation failed for node %d: %s", child_id, exc)
        try:
            edge = graph.edges[-1]
            sem = self.annotator.annotate_edge(
                edge,
                {
                    "url": node.url,
                    "action_desc": interaction.description,
                    "target_url": interaction.target_url or "",
                    "action_template": action_template,
                },
            )
            edge.update(sem)
        except Exception as exc:
            logger.warning("Annotation failed for edge %d->%d: %s", node.node_id, child_id, exc)

    def _dump_debug_html(self, node, page_obs):
        debug_dir = Path("outputs/debug_html")
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug_path = debug_dir / f"node_{node.node_id}.html"
        try:
            debug_path.write_text(page_obs.html or "", encoding="utf-8")
            logger.info("Saved debug HTML to %s", debug_path)
        except Exception as exc:
            logger.warning("Failed to write debug HTML for node %d: %s", node.node_id, exc)

    def _fingerprint_obs(self, obs) -> str:
        return fingerprint_dom(getattr(obs, "html", "") or "")

    @staticmethod
    def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = {
            "gpt-4o-mini": {"prompt": 0.00015 / 1000, "completion": 0.0006 / 1000},
            "gpt-4o": {"prompt": 0.005 / 1000, "completion": 0.015 / 1000},
        }
        for key, rate in pricing.items():
            if key in model:
                return prompt_tokens * rate["prompt"] + completion_tokens * rate["completion"]
        return 0.0

    def _load_selection_state(self):
        try:
            if self.selection_state_path.exists():
                import json

                data = json.loads(self.selection_state_path.read_text(encoding="utf-8"))
                self.visit_counts.update(data.get("visit_counts", {}))
                self.explored_hashes = set(tuple(x) for x in data.get("explored_hashes", []))
                self.unclickable_hashes = set(tuple(x) for x in data.get("unclickable_hashes", []))
                logger.info("Loaded selection state from %s", self.selection_state_path)
        except Exception as exc:
            logger.warning("Failed to load selection state: %s", exc)

    def _save_selection_state(self):
        try:
            import json

            payload = {
                "visit_counts": dict(self.visit_counts),
                "explored_hashes": list(self.explored_hashes),
                "unclickable_hashes": list(self.unclickable_hashes),
            }
            self.selection_state_path.parent.mkdir(parents=True, exist_ok=True)
            self.selection_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved selection state to %s", self.selection_state_path)
        except Exception as exc:
            logger.warning("Failed to save selection state: %s", exc)
