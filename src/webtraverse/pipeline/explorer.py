from __future__ import annotations

import logging
import random
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from ..core import Deduper, ReplayGraph, canonicalize_url, fingerprint_dom, fingerprint_axtree
from ..core.models import ActionSpec
from ..extractors import Interaction, extract_interactions, extract_webarena_actions
from ..io import NodeArtifactWriter
from ..llm.costs import estimate_cost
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
        concurrency: int = 1,
        driver_factory: Optional[Callable[[], Any]] = None,
        phase: str = "base",
        action_format: str | None = None,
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
        self.concurrency = max(1, concurrency)
        self.driver_factory = driver_factory
        self.phase = phase
        self._artifact_writer = NodeArtifactWriter(node_output_dir)
        self.visit_counts = defaultdict(int)
        self.explored_hashes: set[tuple[str, str]] = set()
        self.unclickable_hashes: set[tuple[str, str]] = set()
        base_dir = node_output_dir.parent if isinstance(node_output_dir, Path) else Path("outputs")
        self.selection_state_path = base_dir / "selection_state.json"
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._driver_local = threading.local()
        self._drivers_lock = threading.Lock()
        self._all_drivers: set[Any] = set()
        # ensure main driver is tracked for cleanup when using a pool
        self._all_drivers.add(self.driver)
        self._interrupted = False
        self.bandit_params: Dict[int, Dict[str, float]] = {}
        self._bandit_lock = threading.Lock()
        self._load_selection_state()
        self.action_format = self._resolve_action_format(action_format)

    def _resolve_action_format(self, action_format: Optional[str]) -> str:
        """
        Decide how to format action templates/labels (browsergym vs axtree).
        """
        fmt = (action_format or "auto").lower()
        if fmt in {"browsergym", "webarena"}:
            return "browsergym"
        if fmt in {"axtree", "ax"}:
            return "axtree"
        # auto-infer from driver type
        try:
            from ..drivers import BrowserGymRunner
            from ..drivers import ScriptEnvDriver
            from ..drivers import PlaywrightDriver
        except Exception:
            BrowserGymRunner = ScriptEnvDriver = PlaywrightDriver = None

        if BrowserGymRunner and isinstance(self.driver, BrowserGymRunner):
            return "browsergym"
        if ScriptEnvDriver and isinstance(self.driver, ScriptEnvDriver):
            return "axtree"
        if PlaywrightDriver and isinstance(self.driver, PlaywrightDriver):
            return "axtree"
        return "browsergym"

    def _get_driver(self):
        """
        Return a thread-local driver. When concurrency>1, uses driver_factory to
        create per-thread drivers; otherwise reuses the single driver.
        """
        if self.concurrency <= 1:
            return self.driver
        if not self.driver_factory:
            raise RuntimeError("driver_factory is required when concurrency>1")
        drv = getattr(self._driver_local, "driver", None)
        if drv is None:
            drv = self.driver_factory()
            self._driver_local.driver = drv
            with self._drivers_lock:
                self._all_drivers.add(drv)
        return drv

    def _close_all_drivers(self):
        seen = set()
        with self._drivers_lock:
            drivers = list(self._all_drivers)
        for drv in drivers:
            if drv in seen:
                continue
            seen.add(drv)
            try:
                drv.close()
            except Exception:
                pass

    def _ensure_bandit_state(self, node_id: int) -> None:
        with self._bandit_lock:
            if node_id not in self.bandit_params:
                self.bandit_params[node_id] = {"alpha": 1.0, "beta": 1.0}

    def _sample_bandit(self, node_id: int) -> float:
        with self._bandit_lock:
            params = self.bandit_params.get(node_id) or {"alpha": 1.0, "beta": 1.0}
        try:
            return random.betavariate(params["alpha"], params["beta"])
        except Exception:
            return random.random()

    def _update_bandit(self, node_id: int, successes: int, failures: int) -> None:
        if successes <= 0 and failures <= 0:
            return
        with self._bandit_lock:
            params = self.bandit_params.setdefault(node_id, {"alpha": 1.0, "beta": 1.0})
            if successes > 0:
                params["alpha"] += successes
            if failures > 0:
                params["beta"] += failures

    def _select_node_thompson(self, frontier: set[int]) -> Optional[int]:
        """
        Thompson Sampling over the frontier; pick the node with the highest sampled score.
        """
        best_node = None
        best_score = float("-inf")
        for node_id in sorted(frontier):
            score = self._sample_bandit(node_id)
            if score > best_score:
                best_score = score
                best_node = node_id
        return best_node

    def _snapshot_selection_context(self, node, axtree_text: Optional[str]) -> Dict[str, Any]:
        with self._state_lock:
            context = {
                "unclickable_hashes": list(self.unclickable_hashes),
                "explored_hashes": list(self.explored_hashes),
                "visit_counts": dict(self.visit_counts),
                "node_trace": list(node.trace),
                "action_format": self.action_format,
            }
        if axtree_text:
            context["axtree_text"] = axtree_text
        with self._bandit_lock:
            bandit = self.bandit_params.get(getattr(node, "node_id", -1))
        if bandit:
            context["bandit_params"] = dict(bandit)
        return context
    def explore(self, base_url: str) -> ReplayGraph:
        logger.info(
            "Starting exploration from base_url=%s max_depth=%d max_nodes=%d per_page=%d concurrency=%d",
            base_url,
            self.max_depth,
            self.max_nodes,
            self.per_page,
            self.concurrency,
        )
        self._stop_event.clear()
        self._interrupted = False
        allowed_host = urlparse(base_url).netloc
        graph = ReplayGraph(root_url=base_url)
        try:
            root_id = self._init_root_node(graph, base_url)
            self._explore_parallel(graph, allowed_host, [root_id])
        except KeyboardInterrupt:
            self._interrupted = True
            self._stop_event.set()
            logger.warning("Exploration interrupted by user; saving partial graph with %d nodes.", len(graph.nodes))
        finally:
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
            self._close_all_drivers()
        return graph

    def _init_root_node(self, graph: ReplayGraph, base_url: str) -> int:
        driver = self._get_driver()
        root_obs = driver.reset(base_url)
        root_ax_tree = getattr(root_obs, "ax_tree_text", None) or ""
        root_ax_hash = fingerprint_axtree(root_ax_tree) if root_ax_tree else None
        with self._state_lock:
            self.visit_counts[canonicalize_url(root_obs.url)] += 1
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
                    "ax_tree_hash": root_ax_hash,
                    "valid_actions": [],
                    "qa": [],
                },
            )
            self._ensure_bandit_state(root_id)
        logger.info("Reset done url=%s", root_obs.url)
        logger.info("Root HTML length: %d", len(root_obs.html or ""))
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
        return root_id

    def explore_from_frontier(self, base_url: str, graph: ReplayGraph, frontier_node_ids: List[int]) -> ReplayGraph:
        """
        Continue exploration on an existing graph from provided frontier node ids.
        """
        logger.info(
            "Continuing exploration from %d frontier nodes (current_nodes=%d)",
            len(frontier_node_ids),
            len(graph.nodes),
        )
        self._stop_event.clear()
        self._interrupted = False
        allowed_host = urlparse(base_url).netloc
        self._warm_deduper(graph)
        try:
            frontier_ids = [nid for nid in frontier_node_ids if nid in graph.nodes]
            self._explore_parallel(graph, allowed_host, frontier_ids)
        except KeyboardInterrupt:
            self._stop_event.set()
            self._interrupted = True
            logger.warning("Seeded exploration interrupted; partial graph will be flushed.")
        finally:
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
            self._close_all_drivers()
        return graph

    def _explore_parallel(self, graph: ReplayGraph, allowed_host: str, frontier_ids) -> None:
        frontier: set[int] = set(frontier_ids)
        for nid in list(frontier):
            self._ensure_bandit_state(nid)
        if not frontier:
            return

        frontier_cond = threading.Condition()
        active = 0

        def _get_next_node() -> Optional[int]:
            nonlocal active
            with frontier_cond:
                while True:
                    if self._stop_event.is_set():
                        return None
                    if frontier:
                        node_id = self._select_node_thompson(frontier)
                        if node_id is None:
                            return None
                        frontier.discard(node_id)
                        active += 1
                        return node_id
                    if active == 0:
                        return None
                    frontier_cond.wait(timeout=0.2)

        def _add_children(child_ids: List[int]) -> None:
            with frontier_cond:
                for cid in child_ids:
                    frontier.add(cid)
                    self._ensure_bandit_state(cid)
                frontier_cond.notify_all()

        def _mark_done() -> None:
            nonlocal active
            with frontier_cond:
                active = max(0, active - 1)
                frontier_cond.notify_all()

        def worker():
            driver = self._get_driver()
            while True:
                node_id = _get_next_node()
                if node_id is None:
                    break
                try:
                    node = graph.nodes.get(node_id)
                    if node is None or self._stop_event.is_set():
                        continue
                    children, successes, failures = self._explore_node(graph, node, allowed_host, driver=driver)
                    self._update_bandit(node_id, successes, failures)
                    if children:
                        _add_children(children)
                finally:
                    _mark_done()

        workers = []
        try:
            for _ in range(self.concurrency):
                t = threading.Thread(target=worker, daemon=True)
                t.start()
                workers.append(t)
            for t in workers:
                t.join()
        except KeyboardInterrupt:
            self._stop_event.set()
            self._interrupted = True
            logger.warning("Parallel exploration interrupted; stopping workers.")
            with frontier_cond:
                frontier_cond.notify_all()
        finally:
            self._stop_event.set()
            with frontier_cond:
                frontier_cond.notify_all()
            for t in workers:
                t.join(timeout=1.0)

    def _explore_node(self, graph: ReplayGraph, node, allowed_host: str, driver) -> Tuple[List[int], int, int]:
        if self._stop_event.is_set() or node.depth >= self.max_depth:
            return ([], 0, 0)

        page_obs = driver.restore(node.url, node.storage_state)
        parent_ax_tree_text = getattr(page_obs, "ax_tree_text", None) or ""
        parent_ax_tree_hash = fingerprint_axtree(parent_ax_tree_text) if parent_ax_tree_text else None
        self._refresh_node_artifacts(graph, node, page_obs, parent_ax_tree_hash)
        with self._state_lock:
            self.visit_counts[canonicalize_url(page_obs.url)] += 1
        logger.info("Exploring node_id=%d depth=%d url=%s", node.node_id, node.depth, node.url)
        logger.info("Page HTML length: %d", len(page_obs.html or ""))

        interactions = self._collect_interactions(node, page_obs)
        if len(interactions) == 0:
            self._dump_debug_html(node, page_obs)
            return ([], 0, 1)

        ranked = self._rank_and_sample(node, interactions, getattr(page_obs, "ax_tree_text", None))
        children: List[int] = []
        taken = 0
        successes = 0
        failures = 0
        for interaction in ranked:
            if self._stop_event.is_set():
                break
            if taken >= self.per_page:
                break
            child_id = self._execute_and_record(
                graph,
                node,
                interaction,
                allowed_host,
                driver=driver,
                parent_ax_tree_text=parent_ax_tree_text,
                parent_ax_tree_hash=parent_ax_tree_hash,
            )
            if child_id is not None:
                children.append(child_id)
                successes += 1
                taken += 1
            elif not self._stop_event.is_set():
                failures += 1
            if len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
                break

        try:
            driver.restore(node.url, node.storage_state)
        except Exception:
            pass
        return children, successes, failures

    def _mark_unclickable(self, url: str, interaction: Interaction):
        spec = ActionSpec.from_interaction(interaction)
        h = (canonicalize_url(url), spec.to_edge_label(self.action_format))
        with self._state_lock:
            self.unclickable_hashes.add(h)

    def _mark_explored(self, url: str, spec: ActionSpec):
        h = (canonicalize_url(url), spec.to_edge_label(self.action_format))
        with self._state_lock:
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

        if self.action_format == "browsergym":
            if not use_webarena_props:
                logger.warning(
                    "action_format=browsergym but extra_props missing or unrecognized; skip interactions for url=%s",
                    node.url,
                )
                return []
            interactions = extract_webarena_actions(extra_props, base_url=node.url)
            interactions = interactions or []
            logger.info("Found %d actions from extra properties", len(interactions))
            self._update_node_valid_actions(node.node_id, interactions)
            nav_before = len(interactions)
            interactions = [i for i in interactions if i.target_url]
            logger.info("Filtered to navigational actions: %d -> %d", nav_before, len(interactions))
        else:
            if self.action_format == "axtree" and not getattr(page_obs, "ax_nodes", None):
                logger.warning("action_format=axtree but AX nodes missing; skipping interactions for url=%s", node.url)
                return []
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
        interactions = [i for i in interactions if getattr(i, "action_type", None) in ("click", "type")]
        interactions = self._dedup_interactions(interactions)
        logger.info("Found %d interactions (top %d)", len(interactions), self.per_page * 3)
        return interactions

    def _dedup_interactions(self, interactions: List[Interaction]) -> List[Interaction]:
        seen = set()
        deduped: List[Interaction] = []
        for inter in interactions:
            sig = (
                inter.action_type,
                (inter.description or "").strip().lower(),
                canonicalize_url(inter.target_url or ""),
            )
            if sig in seen:
                continue
            seen.add(sig)
            deduped.append(inter)
        return deduped

    def _update_node_valid_actions(self, node_id: int, interactions: List[Interaction]):
        # placeholder for future metadata persistence; currently no-op
        return

    def _rank_and_sample(
        self,
        node,
        interactions: List[Interaction],
        axtree_text: Optional[str] = None,
    ) -> List[Interaction]:
        selection_context = self._snapshot_selection_context(node, axtree_text)
        try:
            selection_context["phase"] = getattr(self, "phase", "base")
        except Exception:
            selection_context["phase"] = "base"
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

    def _execute_and_record(
        self,
        graph: ReplayGraph,
        node,
        interaction: Interaction,
        allowed_host: str,
        driver=None,
        parent_ax_tree_text: Optional[str] = None,
        parent_ax_tree_hash: Optional[str] = None,
    ) -> Optional[int]:
        driver = driver or self._get_driver()
        if self._stop_event.is_set():
            return None
        if self.require_ax_id and not interaction.ax_id:
            return None
        target_host = urlparse(interaction.target_url or "").netloc if interaction.target_url else allowed_host
        if target_host and allowed_host and target_host != allowed_host:
            logger.info("    Skipping external target host=%s (base_host=%s)", target_host, allowed_host)
            return None

        spec = ActionSpec.from_interaction(interaction)
        logger.info("  Action: %s -> %s", spec.raw_description, spec.target_url)
        next_obs = driver.act(interaction, text_value=interaction.text_hint)
        logger.info("    Visited url=%s", next_obs.url)
        visited_host = urlparse(next_obs.url or "").netloc
        if visited_host and allowed_host and visited_host != allowed_host:
            logger.info("    Skipping external visited host=%s (base_host=%s)", visited_host, allowed_host)
            self._mark_unclickable(node.url, interaction)
            return None
        next_dom = self._fingerprint_obs(next_obs)
        should_skip = False
        with self._state_lock:
            if self._stop_event.is_set() or len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
                return None
            should_skip = self.deduper.should_skip(next_obs.url, next_dom)
            if not should_skip:
                self.deduper.mark(next_obs.url, next_dom)
        if should_skip:
            logger.info("    Skipping (dedup) url=%s", next_obs.url)
            self._mark_unclickable(node.url, interaction)
            return None
        child_ax_tree_text = getattr(next_obs, "ax_tree_text", None) or ""
        child_ax_tree_hash = fingerprint_axtree(child_ax_tree_text) if child_ax_tree_text else None
        child_trace = node.trace + [spec.raw_description or spec.label]
        action_template = spec.to_template(self.action_format)
        edge_label = spec.to_edge_label(self.action_format)
        with self._state_lock:
            if len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
                return None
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
                    "ax_tree_hash": child_ax_tree_hash,
                    "parent_ax_tree_hash": parent_ax_tree_hash,
                    "qa": [],
                },
            )
            self._ensure_bandit_state(child_id)
            edge_idx = len(graph.edges) - 1
            if len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
        if self.annotator:
            self._annotate_child(graph, child_id, node, interaction, next_obs, action_template, edge_idx=edge_idx)

        # enrich edge metadata with original text/selector
        try:
            with self._state_lock:
                if 0 <= edge_idx < len(graph.edges):
                    edge = graph.edges[edge_idx]
                    edge.update(
                        {
                            "action_text": spec.raw_description,
                            "ax_id": spec.ax_id,
                            "selector": interaction.selector,
                            "target_url": spec.target_url,
                            "parent_ax_tree_hash": parent_ax_tree_hash,
                        }
                    )
        except Exception:
            pass

        self._artifact_writer.persist_node(child_id, graph.nodes[child_id], next_obs)
        if parent_ax_tree_text:
            self._artifact_writer.persist_parent_ax_tree(child_id, parent_ax_tree_text)
        self._mark_explored(node.url, spec)
        return child_id

    def _refresh_node_artifacts(self, graph: ReplayGraph, node, obs, ax_tree_hash: Optional[str]) -> None:
        """
        Keep the stored AXTree aligned with the observation used for action selection.
        Skip refresh if the node already has outgoing edges and a recorded hash to avoid
        overwriting snapshots relied upon by existing children.
        """
        if not self._artifact_writer or obs is None:
            return
        with self._state_lock:
            has_children = any(e.get("from") == node.node_id for e in graph.edges)
            if has_children and node.metadata.get("ax_tree_hash"):
                return
            node.metadata["ax_nodes_count"] = len(getattr(obs, "ax_nodes", []) or [])
            if ax_tree_hash:
                node.metadata["ax_tree_hash"] = ax_tree_hash
        self._artifact_writer.persist_node(node.node_id, node, obs)

    def _annotate_child(self, graph: ReplayGraph, child_id: int, node, interaction: Interaction, next_obs, action_template: str, edge_idx: Optional[int] = None):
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
            target_edge = None
            if edge_idx is not None and 0 <= edge_idx < len(graph.edges):
                target_edge = graph.edges[edge_idx]
            elif graph.edges:
                target_edge = graph.edges[-1]
            if target_edge is None:
                return
            sem = self.annotator.annotate_edge(
                target_edge,
                {
                    "url": node.url,
                    "action_desc": interaction.description,
                    "target_url": interaction.target_url or "",
                    "action_template": action_template,
                },
            )
            target_edge.update(sem)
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
        """
        Build a stable node identifier using URL + AXTree hash when available.
        Falls back to DOM hash only if AXTree text is missing.
        """
        axtree_text = getattr(obs, "ax_tree_text", None) or getattr(obs, "axtree_object", None)
        if axtree_text:
            base_hash = fingerprint_axtree(str(axtree_text))
        else:
            logger.warning("AXTree text missing; falling back to DOM fingerprint for %s", getattr(obs, "url", ""))
            base_hash = fingerprint_dom(getattr(obs, "html", "") or "")
        canon = canonicalize_url(getattr(obs, "url", ""))
        payload = f"{canon}|{base_hash}"
        try:
            import hashlib

            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
        except Exception:
            return payload

    @staticmethod
    def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        return estimate_cost(model, prompt_tokens, completion_tokens)

    def _load_selection_state(self):
        try:
            if self.selection_state_path.exists():
                import json

                data = json.loads(self.selection_state_path.read_text(encoding="utf-8"))
                with self._state_lock:
                    self.visit_counts.update(data.get("visit_counts", {}))
                    self.explored_hashes = set(tuple(x) for x in data.get("explored_hashes", []))
                    self.unclickable_hashes = set(tuple(x) for x in data.get("unclickable_hashes", []))
                bandits = data.get("bandit_params") or {}
                if isinstance(bandits, dict):
                    with self._bandit_lock:
                        for k, v in bandits.items():
                            try:
                                node_id = int(k)
                            except Exception:
                                continue
                            alpha = 1.0
                            beta = 1.0
                            if isinstance(v, dict):
                                alpha = float(v.get("alpha", 1.0))
                                beta = float(v.get("beta", 1.0))
                            self.bandit_params[node_id] = {"alpha": alpha, "beta": beta}
                logger.info("Loaded selection state from %s", self.selection_state_path)
        except Exception as exc:
            logger.warning("Failed to load selection state: %s", exc)

    def _save_selection_state(self):
        try:
            import json

            with self._state_lock:
                payload = {
                    "visit_counts": dict(self.visit_counts),
                    "explored_hashes": list(self.explored_hashes),
                    "unclickable_hashes": list(self.unclickable_hashes),
                }
            with self._bandit_lock:
                payload["bandit_params"] = {
                    str(k): {"alpha": v.get("alpha", 1.0), "beta": v.get("beta", 1.0)} for k, v in self.bandit_params.items()
                }
            self.selection_state_path.parent.mkdir(parents=True, exist_ok=True)
            self.selection_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved selection state to %s", self.selection_state_path)
        except Exception as exc:
            logger.warning("Failed to save selection state: %s", exc)

    def _warm_deduper(self, graph: ReplayGraph) -> None:
        with self._state_lock:
            for node in graph.nodes.values():
                try:
                    self.deduper.mark(node.url, node.dom_hash)
                except Exception:
                    continue
