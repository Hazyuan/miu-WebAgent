from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.parse import urlparse

from ..core import Deduper, ReplayGraph, canonicalize_url, fingerprint_axtree, fingerprint_dom
from ..core.models import ActionSpec
from ..extractors import Interaction
from ..io import NodeArtifactWriter
from .explorer import ReplayTreeExplorer
from .driver_manager import DriverManager

logger = logging.getLogger(__name__)


@dataclass
class SeedNode:
    source_node_id: int
    url: str
    storage_state: Optional[Any]
    trace: List[str]
    depth: int = 0


def load_seed_graph(graph_path: Path) -> Dict[str, Any]:
    return json.loads(graph_path.read_text(encoding="utf-8"))


def _bucket_key(url: str) -> str:
    parsed = urlparse(url or "")
    parts = [p for p in (parsed.path or "").split("/") if p]
    prefix = "/".join(parts[:2]) if parts else "/"
    return f"{parsed.netloc}/{prefix}"


def select_frontier_diverse(
    nodes: Iterable[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
    limit: int,
    visit_counts: Optional[Dict[str, int]] = None,
) -> List[SeedNode]:
    visit_counts = visit_counts or {}
    node_list = list(nodes)
    if not node_list:
        return []
    max_depth = max(n.get("depth", 0) for n in node_list)
    frontier = [n for n in node_list if n.get("depth", 0) == max_depth]
    if not frontier:
        return []

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for n in frontier:
        buckets[_bucket_key(n.get("url", ""))].append(n)

    def score(node: Dict[str, Any]) -> float:
        url = canonicalize_url(node.get("url", ""))
        visits = visit_counts.get(url, 0)
        return 1.0 / (1.0 + (0.0 if visits <= 0 else (1.0 + visits) ** 0.5))

    for key in buckets:
        buckets[key].sort(key=lambda n: (score(n), -int(n.get("node_id", 0))), reverse=True)

    selected: List[SeedNode] = []
    bucket_keys = sorted(buckets.keys())
    while bucket_keys and len(selected) < limit:
        next_keys = []
        for key in bucket_keys:
            if len(selected) >= limit:
                break
            if not buckets[key]:
                continue
            n = buckets[key].pop(0)
            selected.append(
                SeedNode(
                    source_node_id=int(n.get("node_id", -1)),
                    url=n.get("url", ""),
                    storage_state=n.get("storage_state"),
                    trace=list(n.get("trace") or []),
                    depth=int(n.get("depth", 0)),
                )
            )
            if buckets[key]:
                next_keys.append(key)
        bucket_keys = next_keys
    return selected


def select_all_diverse(
    nodes: Iterable[Dict[str, Any]],
    limit: int,
    visit_counts: Optional[Dict[str, int]] = None,
) -> List[SeedNode]:
    visit_counts = visit_counts or {}
    node_list = list(nodes)
    if not node_list:
        return []

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for n in node_list:
        buckets[_bucket_key(n.get("url", ""))].append(n)

    def score(node: Dict[str, Any]) -> float:
        url = canonicalize_url(node.get("url", ""))
        visits = visit_counts.get(url, 0)
        return 1.0 / (1.0 + (0.0 if visits <= 0 else (1.0 + visits) ** 0.5))

    for key in buckets:
        buckets[key].sort(key=lambda n: (score(n), -int(n.get("node_id", 0))), reverse=True)

    selected: List[SeedNode] = []
    bucket_keys = sorted(buckets.keys())
    while bucket_keys and len(selected) < limit:
        next_keys = []
        for key in bucket_keys:
            if len(selected) >= limit:
                break
            if not buckets[key]:
                continue
            n = buckets[key].pop(0)
            selected.append(
                SeedNode(
                    source_node_id=int(n.get("node_id", -1)),
                    url=n.get("url", ""),
                    storage_state=n.get("storage_state"),
                    trace=list(n.get("trace") or []),
                    depth=int(n.get("depth", 0)),
                )
            )
            if buckets[key]:
                next_keys.append(key)
        bucket_keys = next_keys
    return selected


class FineGrainedExplorer(ReplayTreeExplorer):
    """
    Fine-grained exploration that treats AXTree changes as new states.
    """

    def __init__(
        self,
        driver,
        policy,
        deduper: Optional[Deduper] = None,
        max_depth: int = 1,
        max_nodes: int = 64,
        per_node: int = 4,
        node_output_dir: Optional[Path] = None,
        prompt_log_path: Optional[Path] = None,
        driver_manager: Optional[DriverManager] = None,
        fingerprint_fn=None,
        stay_on_page: bool = False,
        concurrency: int = 1,
        driver_factory: Optional[Callable[[], Any]] = None,
        expected_node_dir: Optional[Path] = None,
    ):
        super().__init__(
            driver=driver,
            policy=policy,
            deduper=deduper or Deduper(dedup_mode="axtree"),
            dedup_mode="axtree",
            max_depth=max_depth,
            max_nodes=max_nodes,
            per_page=per_node,
            node_output_dir=node_output_dir,
            annotator=None,
            require_ax_id=False,
            phase="fine-grained",
            driver_manager=driver_manager,
            fingerprint_fn=fingerprint_fn,
            stay_on_page=stay_on_page,
            concurrency=concurrency,
            driver_factory=driver_factory,
            expected_node_dir=expected_node_dir,
        )
        self.per_node = per_node
        self.prompt_log_path = prompt_log_path
        self.url_node_ids: Dict[str, int] = {}
        self._next_url_node_id = 0
        self.url_state_index: Dict[int, Dict[str, int]] = defaultdict(dict)
        self.state_index: Dict[str, int] = {}
        self.edge_keys: set[tuple[int, int, str]] = set()
        self.stage_stats = {
            "new_nodes": 0,
            "new_edges": 0,
            "reused_edges": 0,
            "no_change_actions": 0,
        }
        self._prompt_writer = None
        if self.prompt_log_path:
            self.prompt_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._prompt_writer = self.prompt_log_path.open("a", encoding="utf-8")

    def close(self):
        if self._prompt_writer:
            self._prompt_writer.close()
        if self.driver_manager:
            self.driver_manager.close_all()
        else:
            self.driver.close()

    def explore_from_seeds(
        self,
        base_url: str,
        seeds: List[SeedNode],
        source_graph_path: str,
        base_graph: Optional[ReplayGraph] = None,
    ) -> ReplayGraph:
        logger.info("Starting fine-grained exploration from %d seeds", len(seeds))
        allowed_host = urlparse(base_url).netloc
        graph = base_graph or ReplayGraph(root_url=base_url)
        # mark existing states to avoid re-adding them
        self._warm_deduper(graph)
        frontier = deque()
        self._stop_event.clear()
        self._interrupted = False
        for seed in seeds:
            if len(graph.nodes) >= self.max_nodes:
                break
            seed_id = self._add_seed_node(graph, seed, source_graph_path)
            if seed_id is not None:
                frontier.append((seed_id, 0))

        with nullcontext():
            try:
                if self.concurrency > 1:
                    self._explore_parallel_fine(graph, allowed_host, list(frontier))
                else:
                    while frontier and len(graph.nodes) < self.max_nodes and not self._stop_event.is_set():
                        node_id, fine_depth = frontier.popleft()
                        node = graph.nodes[node_id]
                        if fine_depth >= self.max_depth:
                            continue
                        page_obs = self._restore_node(node, self.driver)
                        self.visit_counts[canonicalize_url(page_obs.url)] += 1
                        persist_start = time.perf_counter()
                        self._artifact_writer.persist_node(node.node_id, node, page_obs)
                        self._record_timing("persist.parent_snapshot", persist_start)
                        interactions = self._collect_interactions(node, page_obs)
                        if len(interactions) == 0:
                            self._dump_debug_html(node, page_obs)
                            continue
                        ranked = self._rank_and_sample(
                            node,
                            interactions,
                            getattr(page_obs, "ax_tree_text", None),
                            ax_nodes=getattr(page_obs, "ax_nodes", None),
                        )
                        self._log_prompt(node, interactions)
                        taken = 0
                        first_action = True
                        for interaction in ranked:
                            if self._stop_event.is_set():
                                break
                            if taken >= self.per_node:
                                break
                            if not first_action:
                                try:
                                    self._restore_node(node, self.driver)
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to restore node=%s before action=%s: %s",
                                        getattr(node, "node_id", None),
                                        getattr(interaction, "description", ""),
                                        exc,
                                    )
                                    continue
                            first_action = False
                            child_id = self._execute_and_record(graph, node, interaction, allowed_host)
                            if child_id is not None:
                                frontier.append((child_id, fine_depth + 1))
                                taken += 1
                        if self._stop_event.is_set():
                            break
                        try:
                            self.driver.restore(node.url, node.storage_state)
                        except Exception:
                            pass
            except KeyboardInterrupt:
                self._stop_event.set()
                self._interrupted = True
                logger.warning("Fine-grained exploration interrupted; partial graph will be flushed.")
            finally:
                logger.info("Finished fine-grained exploration: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
                self.stage_stats["seed_nodes"] = len(seeds)
                self.stage_stats["novel_nodes"] = max(0, self.stage_stats["new_nodes"])
                if hasattr(self.policy, "call_count"):
                    prompt_tokens = getattr(self.policy, "total_prompt_tokens", 0)
                    completion_tokens = getattr(self.policy, "total_completion_tokens", 0)
                    cost = self._estimate_cost(getattr(self.policy, "model", ""), prompt_tokens, completion_tokens)
                    logger.info(
                        "LLM policy stats: calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                        getattr(self.policy, "call_count", "N/A"),
                        prompt_tokens,
                        completion_tokens,
                        cost,
                    )
                self._save_selection_state()
                self._log_timing_summary()
        return graph

    def _explore_parallel_fine(self, graph: ReplayGraph, allowed_host: str, frontier_items: List[tuple[int, int]]) -> None:
        frontier: queue.Queue = queue.Queue()
        for item in frontier_items:
            node_id, fine_depth = item
            if node_id in graph.nodes:
                frontier.put((node_id, fine_depth))
        if frontier.empty():
            return

        def worker():
            logger.info("Worker started thread=%s", self._thread_label())
            driver = self._get_driver()
            while not self._stop_event.is_set():
                try:
                    node_id, fine_depth = frontier.get(timeout=0.2)
                except queue.Empty:
                    if self._stop_event.is_set() and frontier.empty():
                        break
                    continue
                try:
                    if self._stop_event.is_set():
                        continue
                    node = graph.nodes.get(node_id)
                    if node is None or fine_depth >= self.max_depth:
                        continue
                    with self._state_lock:
                        if len(graph.nodes) >= self.max_nodes:
                            self._stop_event.set()
                            continue
                    page_obs = self._restore_node(node, driver)
                    with self._state_lock:
                        self.visit_counts[canonicalize_url(page_obs.url)] += 1
                    self._artifact_writer.persist_node(node.node_id, node, page_obs)
                    interactions = self._collect_interactions(node, page_obs)
                    if len(interactions) == 0:
                        self._dump_debug_html(node, page_obs)
                        continue
                    ranked = self._rank_and_sample(
                        node,
                        interactions,
                        getattr(page_obs, "ax_tree_text", None),
                        ax_nodes=getattr(page_obs, "ax_nodes", None),
                    )
                    self._log_prompt(node, interactions)
                    taken = 0
                    first_action = True
                    for interaction in ranked:
                        if self._stop_event.is_set():
                            break
                        if taken >= self.per_node:
                            break
                        if not first_action:
                            try:
                                self._restore_node(node, driver)
                            except Exception as exc:
                                logger.warning(
                                    "Failed to restore node=%s before action=%s: %s",
                                    getattr(node, "node_id", None),
                                    getattr(interaction, "description", ""),
                                    exc,
                                )
                                continue
                        first_action = False
                        child_id = self._execute_and_record(graph, node, interaction, allowed_host, driver=driver)
                        if child_id is not None:
                            frontier.put((child_id, fine_depth + 1))
                            taken += 1
                        with self._state_lock:
                            if len(graph.nodes) >= self.max_nodes:
                                self._stop_event.set()
                                break
                    try:
                        driver.restore(node.url, node.storage_state)
                    except Exception:
                        pass
                finally:
                    frontier.task_done()
            logger.info("Worker exiting thread=%s", self._thread_label())

        workers = []
        try:
            for i in range(self.concurrency):
                t = threading.Thread(target=worker, name=f"fine-worker-{i}", daemon=True)
                t.start()
                workers.append(t)
            frontier.join()
        except KeyboardInterrupt:
            self._stop_event.set()
            self._interrupted = True
            logger.warning("Fine-grained parallel exploration interrupted; draining queue.")
        finally:
            self._stop_event.set()
            while not frontier.empty():
                try:
                    frontier.get_nowait()
                    frontier.task_done()
                except queue.Empty:
                    break
            for t in workers:
                t.join(timeout=1.0)

    def _add_seed_node(self, graph: ReplayGraph, seed: SeedNode, source_graph_path: str) -> Optional[int]:
        if seed.source_node_id in graph.nodes:
            node = graph.nodes[seed.source_node_id]
            node.metadata.setdefault("replay_actions", [])
            node.metadata.setdefault("replay_root_url", seed.url or node.url)
            obs = self._restore_node(node, self.driver)
            self.visit_counts[canonicalize_url(obs.url)] += 1
            state_id = self._fingerprint_obs(obs)
            url_node_id = self._assign_url_node_id(obs.url)
            node.metadata.setdefault("source_graph_path", source_graph_path)
            node.metadata.setdefault("source_node_id", seed.source_node_id)
            node.metadata.setdefault("seed", True)
            node.metadata.setdefault("origin", "base")
            node.metadata.setdefault("state_id", state_id)
            node.metadata.setdefault("url_node_id", url_node_id)
            node.metadata.setdefault("ax_nodes_count", len(getattr(obs, "ax_nodes", []) or []))
            self.state_index[state_id] = node.node_id
            self._record_url_state(url_node_id, state_id, node.node_id)
            self._artifact_writer.persist_node(node.node_id, node, obs)
            return node.node_id
        obs = self.driver.restore(seed.url, seed.storage_state)
        self.visit_counts[canonicalize_url(obs.url)] += 1
        state_id = self._fingerprint_obs(obs)
        url_node_id = self._assign_url_node_id(obs.url)
        if self.deduper.should_skip(obs.url, state_id):
            return None
        self.deduper.mark(obs.url, state_id)
        node_id = graph.add_node(
            url=canonicalize_url(obs.url),
            dom_hash=state_id,
            depth=0,
            parent_id=None,
            action_from_parent=None,
            storage_state=obs.storage_state,
            trace=seed.trace,
            metadata={
                "source_node_id": seed.source_node_id,
                "source_graph_path": source_graph_path,
                "state_id": state_id,
                "url_node_id": url_node_id,
                "seed": True,
                "origin": "fine_grained",
                "ax_nodes_count": len(getattr(obs, "ax_nodes", []) or []),
                "qa": [],
                "replay_actions": [],
                "replay_root_url": seed.url or obs.url,
            },
        )
        self.state_index[state_id] = node_id
        self._record_url_state(url_node_id, state_id, node_id)
        persist_start = time.perf_counter()
        self._artifact_writer.persist_node(node_id, graph.nodes[node_id], obs)
        self._record_timing("persist.node", persist_start)
        self.stage_stats["new_nodes"] += 1
        return node_id

    def _execute_and_record(self, graph: ReplayGraph, node, interaction: Interaction, allowed_host: str, driver=None) -> Optional[int]:
        if self._stop_event.is_set():
            return None
        driver = driver or self.driver
        spec = ActionSpec.from_interaction(interaction)
        if interaction.action_type == "type" and not (interaction.text_hint or "").strip():
            logger.info(
                "    Skipping type action without LLM text: desc=%s ax_id=%s",
                getattr(interaction, "description", ""),
                getattr(interaction, "ax_id", None),
            )
            return None
        target_host = urlparse(interaction.target_url or "").netloc if interaction.target_url else allowed_host
        if target_host and allowed_host and target_host != allowed_host:
            logger.info("    Skipping external target host=%s (base_host=%s)", target_host, allowed_host)
            return None
        logger.info("  Action: %s -> %s thread=%s", spec.raw_description, spec.target_url, self._thread_label())
        act_start = time.perf_counter()
        next_obs = driver.act(interaction, text_value=interaction.text_hint)
        self._record_timing("driver.act", act_start)
        visited_host = urlparse(next_obs.url or "").netloc
        if visited_host and allowed_host and visited_host != allowed_host:
            logger.info("    Skipping external visited host=%s (base_host=%s)", visited_host, allowed_host)
            self._mark_unclickable(node.url, interaction)
            return None
        if self.stay_on_page:
            from_url = canonicalize_url(node.url)
            to_url = canonicalize_url(next_obs.url or "")
            if to_url and to_url != from_url:
                logger.info("    stay_on_page enabled; skip navigation from %s to %s", from_url, to_url)
                self._mark_unclickable(node.url, interaction)
                return None
        fp_start = time.perf_counter()
        next_state_id = self._fingerprint_obs(next_obs)
        self._record_timing("fingerprint", fp_start)
        if next_state_id == node.metadata.get("state_id"):
            with self._state_lock:
                self.stage_stats["no_change_actions"] += 1
            self._mark_unclickable(node.url, interaction)
            return None
        replay_actions = list(node.metadata.get("replay_actions", []))
        replay_actions.append(
            {
                "action_type": spec.action_type,
                "ax_id": spec.ax_id,
                "description": spec.raw_description or interaction.description or "",
                "selector": interaction.selector,
                "xpath": interaction.xpath,
                "text_hint": spec.text_hint or interaction.text_hint,
                "target_url": spec.target_url,
            }
        )
        replay_root_url = node.metadata.get("replay_root_url") or node.url
        child_id = None
        existing_id = None
        should_skip = False
        with self._state_lock:
            existing_id = self.state_index.get(next_state_id)
            url_node_id = self._assign_url_node_id(next_obs.url)
            if existing_id is not None:
                self._record_url_state(url_node_id, next_state_id, existing_id)
                self._add_edge(graph, node.node_id, existing_id, spec.to_edge_label(), interaction, spec)
                self.stage_stats["reused_edges"] += 1
                existing_node = graph.nodes.get(existing_id)
                if existing_node is not None:
                    existing_node.metadata.setdefault("replay_actions", replay_actions)
                    existing_node.metadata.setdefault("replay_root_url", replay_root_url)
            else:
                dedup_start = time.perf_counter()
                if self.deduper.should_skip(next_obs.url, next_state_id):
                    should_skip = True
                else:
                    if len(graph.nodes) >= self.max_nodes:
                        self._stop_event.set()
                        return None
                    self.deduper.mark(next_obs.url, next_state_id)
                self._record_timing("dedup", dedup_start)
                child_trace = node.trace + [spec.raw_description or spec.label]
                add_start = time.perf_counter()
                child_id = graph.add_node(
                    url=canonicalize_url(next_obs.url),
                    dom_hash=next_state_id,
                    depth=node.depth + 1,
                    parent_id=node.node_id,
                    action_from_parent=spec.to_edge_label(),
                    storage_state=next_obs.storage_state,
                    trace=child_trace,
                    metadata={
                        "selector": interaction.selector,
                        "xpath": interaction.xpath,
                        "action_type": spec.action_type,
                        "target_url": spec.target_url,
                        "ax_id_parent": spec.ax_id,
                        "action_desc_parent": interaction.description or spec.raw_description,
                        "action_template_parent": spec.to_template(),
                        "ax_nodes_count": len(getattr(next_obs, "ax_nodes", []) or []),
                        "state_id": next_state_id,
                        "url_node_id": url_node_id,
                        "seed": False,
                        "origin": "fine_grained",
                        "replay_actions": replay_actions,
                        "replay_root_url": replay_root_url,
                        "qa": [],
                    },
                )
                self._record_timing("graph.add_node", add_start)
                self.state_index[next_state_id] = child_id
                try:
                    edge = graph.edges[-1]
                    edge.update(
                        {
                            "action_text": spec.raw_description,
                            "ax_id": spec.ax_id,
                            "selector": interaction.selector,
                            "xpath": interaction.xpath,
                            "target_url": spec.target_url,
                        }
                    )
                    edge_key = (edge.get("from", -1), edge.get("to", -1), edge.get("action") or "")
                    self.edge_keys.add(edge_key)
                except Exception:
                    pass
                self._record_url_state(url_node_id, next_state_id, child_id)
                self.stage_stats["new_nodes"] += 1
                self.stage_stats["new_edges"] += 1
        if existing_id is not None:
            self._mark_explored(node.url, spec)
            return None
        if should_skip:
            self._mark_unclickable(node.url, interaction)
            return None
        if child_id is None:
            return None
        persist_start = time.perf_counter()
        self._artifact_writer.persist_node(child_id, graph.nodes[child_id], next_obs)
        self._record_timing("persist.node", persist_start)
        self._mark_explored(node.url, spec)
        return child_id

    def _assign_url_node_id(self, url: str) -> int:
        canon = canonicalize_url(url)
        if canon in self.url_node_ids:
            return self.url_node_ids[canon]
        url_node_id = self._next_url_node_id
        self._next_url_node_id += 1
        self.url_node_ids[canon] = url_node_id
        return url_node_id

    def _record_url_state(self, url_node_id: int, state_id: str, node_id: int) -> None:
        self.url_state_index[url_node_id][state_id] = node_id

    def _fingerprint_obs(self, obs) -> str:
        if getattr(self, "_fingerprint_fn", None):
            try:
                base_hash = self._fingerprint_fn(obs)
            except Exception:
                base_hash = fingerprint_dom(getattr(obs, "html", "") or "")
        else:
            axtree_text = getattr(obs, "ax_tree_text", None)
            base_hash = fingerprint_axtree(axtree_text) if axtree_text else fingerprint_dom(getattr(obs, "html", "") or "")
        canon = canonicalize_url(getattr(obs, "url", ""))
        payload = f"{canon}|{base_hash}"
        try:
            import hashlib

            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
        except Exception:
            return payload

    def _add_edge(self, graph: ReplayGraph, src_id: int, dst_id: int, action_label: str, interaction: Interaction, spec: ActionSpec) -> None:
        edge_key = (src_id, dst_id, action_label or "")
        if edge_key in self.edge_keys:
            return
        graph.edges.append(
            {
                "from": src_id,
                "to": dst_id,
                "action": action_label,
                "action_text": spec.raw_description,
                "ax_id": spec.ax_id,
                "selector": interaction.selector,
                "xpath": interaction.xpath,
                "target_url": spec.target_url,
            }
        )
        self.edge_keys.add(edge_key)
        self.stage_stats["new_edges"] += 1

    def _log_prompt(self, node, interactions: List[Interaction]) -> None:
        if not self._prompt_writer:
            return
        policy = self.policy
        payload = {
            "node_id": node.node_id,
            "url": node.url,
            "trace": node.trace,
            "candidates": [
                {
                    "action_type": inter.action_type,
                    "description": inter.description,
                    "selector": inter.selector,
                    "xpath": inter.xpath,
                    "target_url": inter.target_url,
                    "ax_id": inter.ax_id,
                }
                for inter in interactions
            ],
            "prompt": getattr(policy, "last_prompt_messages", None),
            "response": getattr(policy, "last_raw_response", None),
        }
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._state_lock:
            self._prompt_writer.write(line)
            self._prompt_writer.flush()
