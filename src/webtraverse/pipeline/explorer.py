from __future__ import annotations

import difflib
import json
import logging
import re
import queue
import threading
import time
from contextlib import nullcontext
from collections import deque, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from ..core import Deduper, ReplayGraph, canonicalize_url, fingerprint_dom, normalize_text
from ..core.models import ActionSpec
from ..extractors import Interaction, extract_interactions_ax
from ..io import NodeArtifactWriter
from ..llm.costs import estimate_cost
from .annotate import AnnotationPipeline
from .driver_manager import DriverManager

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
        driver_manager: Optional[DriverManager] = None,
        fingerprint_fn: Optional[Callable[[object], str]] = None,
        stay_on_page: bool = False,
        expected_node_dir: Optional[Path] = None,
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
        self.driver_manager = driver_manager
        self.phase = phase
        self._fingerprint_fn = fingerprint_fn
        self._artifact_writer = NodeArtifactWriter(node_output_dir)
        self.visit_counts = defaultdict(int)
        self.explored_hashes: set[tuple[str, str]] = set()
        self.unclickable_hashes: set[tuple[str, str]] = set()
        self.explored_semantics: set[tuple[str, str]] = set()
        self.unclickable_semantics: set[tuple[str, str]] = set()
        base_dir = node_output_dir.parent if isinstance(node_output_dir, Path) else Path("outputs")
        self.selection_state_path = base_dir / "selection_state.json"
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._driver_local = threading.local()
        self._drivers_lock = threading.Lock()
        self._all_drivers: set[Any] = set()
        self._timing = defaultdict(float)
        self._timing_counts = defaultdict(int)
        self._timing_lock = threading.Lock()
        self._replay_stats = defaultdict(int)
        self._restore_debug_path = base_dir / "restore_debug.jsonl"
        self._expected_node_dir = expected_node_dir
        # ensure main driver is tracked for cleanup when using a pool
        self._all_drivers.add(self.driver)
        if self.driver_manager:
            self.driver_manager.register(self.driver)
        self._interrupted = False
        self._load_selection_state()
        self.stay_on_page = stay_on_page

    def _get_driver(self):
        """
        Return a thread-local driver. When concurrency>1, uses driver_factory to
        create per-thread drivers; otherwise reuses the single driver.
        """
        if self.concurrency <= 1:
            return self.driver
        if self.driver_manager:
            return self.driver_manager.acquire(self._driver_local)
        if not self.driver_factory:
            raise RuntimeError("driver_factory is required when concurrency>1")
        drv = getattr(self._driver_local, "driver", None)
        if drv is None:
            drv = self.driver_factory()
            self._driver_local.driver = drv
            with self._drivers_lock:
                self._all_drivers.add(drv)
        return drv

    @staticmethod
    def _thread_label() -> str:
        t = threading.current_thread()
        return f"{t.name}:{t.ident}"

    def _record_timing(self, key: str, start: float) -> float:
        duration = time.perf_counter() - start
        with self._timing_lock:
            self._timing[key] += duration
            self._timing_counts[key] += 1
        return duration

    def _log_timing_summary(self) -> None:
        with self._timing_lock:
            totals = dict(self._timing)
            counts = dict(self._timing_counts)
        if not totals:
            return
        items = sorted(totals.items(), key=lambda x: x[1], reverse=True)
        parts = []
        for key, total in items[:10]:
            count = counts.get(key, 0)
            avg = (total / count) if count else 0.0
            parts.append(f"{key}={total:.2f}s n={count} avg={avg:.3f}s")
        logger.info("Timing summary: %s", " | ".join(parts))

    def _record_replay_stat(self, key: str) -> None:
        with self._state_lock:
            self._replay_stats[key] += 1

    def _log_replay_summary(self) -> None:
        with self._state_lock:
            stats = dict(self._replay_stats)
        if not stats:
            return
        order = ("attempted", "succeeded", "failed", "mismatched", "skipped", "direct")
        parts = [f"{key}={stats[key]}" for key in order if key in stats]
        extras = sorted(k for k in stats.keys() if k not in order)
        parts.extend(f"{key}={stats[key]}" for key in extras)
        logger.info("Replay summary: %s", " | ".join(parts))

    def _close_all_drivers(self):
        if self.driver_manager:
            self.driver_manager.close_all()
            return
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

    def _snapshot_selection_context(self, node, axtree_text: Optional[str]) -> Dict[str, Any]:
        with self._state_lock:
            context = {
                "unclickable_hashes": list(self.unclickable_hashes),
                "explored_hashes": list(self.explored_hashes),
                "unclickable_semantics": list(self.unclickable_semantics),
                "explored_semantics": list(self.explored_semantics),
                "visit_counts": dict(self.visit_counts),
                "node_trace": list(node.trace),
            }
        if axtree_text:
            context["axtree_text"] = axtree_text
        return context

    _AX_LINE_RE = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+(?:'[^']*'|\"[^\"]*\")")

    def _extract_in_page_hint_ids(self, axtree_text: Optional[str]) -> set[str]:
        if not axtree_text:
            return set()
        in_page_ids: set[str] = set()
        attr_tokens = ("haspopup:", "expanded:", "controls:", "selected:")
        in_page_containers = {"tablist", "menubar", "menu", "toolbar", "listbox"}
        in_page_roles = {"link", "tab", "menuitem"}
        stack: list[tuple[int, str]] = []
        for line in axtree_text.splitlines():
            stripped = line.lstrip("\t")
            depth = len(line) - len(stripped)
            m = self._AX_LINE_RE.match(stripped)
            if not m:
                continue
            node_id = m.group(1)
            role = m.group(2).lower()
            while stack and depth <= stack[-1][0]:
                stack.pop()
            lower = stripped.lower()
            if any(token in lower for token in attr_tokens):
                in_page_ids.add(node_id)
            if any(r in in_page_containers for _, r in stack) and role in in_page_roles:
                in_page_ids.add(node_id)
            stack.append((depth, role))
        return in_page_ids

    def _is_base_functional_action(self, interaction: Interaction) -> bool:
        if interaction.action_type == "type":
            return True
        text = normalize_text(f"{interaction.description or ''} {interaction.text_hint or ''}").lower()
        if not text:
            return False
        keywords = ("search", "find", "query", "keyword", "filter", "apply", "submit", "go")
        return any(k in text for k in keywords)

    def _filter_interactions_by_phase(
        self,
        interactions: List[Interaction],
        current_url: str,
        axtree_text: Optional[str] = None,
    ) -> List[Interaction]:
        phase = (self.phase or "").lower()
        in_page_hint_ids = self._extract_in_page_hint_ids(axtree_text)
        if phase.startswith("base"):
            nav_new: List[Interaction] = []
            functional: List[Interaction] = []
            same_url = 0
            no_url = 0
            tablist_hint = 0
            for inter in interactions:
                if inter.target_url:
                    if canonicalize_url(inter.target_url) != current_url:
                        if inter.ax_id and str(inter.ax_id) in in_page_hint_ids:
                            tablist_hint += 1
                        nav_new.append(inter)
                    else:
                        same_url += 1
                        if self._is_base_functional_action(inter):
                            functional.append(inter)
                else:
                    no_url += 1
                    if self._is_base_functional_action(inter):
                        functional.append(inter)
            filtered = nav_new + functional
            if len(filtered) != len(interactions):
                logger.info(
                    "Filtered base interactions: total=%d nav_new=%d same_url=%d no_url=%d tablist_hint=%d functional=%d -> %d",
                    len(interactions),
                    len(nav_new),
                    same_url,
                    no_url,
                    tablist_hint,
                    len(functional),
                    len(filtered),
                )
            return filtered
        if phase.startswith("fine"):
            in_page: List[Interaction] = []
            nav_new = 0
            tablist_hint = 0
            for inter in interactions:
                if inter.target_url:
                    if canonicalize_url(inter.target_url) == current_url:
                        in_page.append(inter)
                    else:
                        if inter.ax_id and str(inter.ax_id) in in_page_hint_ids:
                            tablist_hint += 1
                            in_page.append(inter)
                        else:
                            nav_new += 1
                else:
                    in_page.append(inter)
            if len(in_page) != len(interactions):
                logger.info(
                    "Filtered fine interactions to stay on page: total=%d nav_new=%d tablist_hint=%d -> %d",
                    len(interactions),
                    nav_new,
                    tablist_hint,
                    len(in_page),
                )
            return in_page
        return interactions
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
        # Signal guard disabled to avoid intercepting SIGINT.
        guard = nullcontext()
        with guard:
            try:
                root_id = self._init_root_node(graph, base_url)
                if self.concurrency > 1:
                    self._explore_parallel(graph, allowed_host, [root_id])
                else:
                    self._explore_sequential(graph, allowed_host, root_id)
            except KeyboardInterrupt:
                self._interrupted = True
                self._stop_event.set()
                logger.warning("Exploration interrupted by user; saving partial graph with %d nodes.", len(graph.nodes))
            finally:
                logger.info("Finished exploration: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
                self._save_selection_state()
                self._log_timing_summary()
                self._log_replay_summary()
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
        reset_start = time.perf_counter()
        root_obs = driver.reset(base_url)
        self._record_timing("driver.reset", reset_start)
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
                    "qa": [],
                },
            )
        logger.info("Reset done url=%s thread=%s", root_obs.url, self._thread_label())
        logger.info("Root HTML length: %d", len(root_obs.html or ""))
        if self.annotator:
            try:
                ann_start = time.perf_counter()
                node_payload = {"url": graph.nodes[root_id].url, **graph.nodes[root_id].metadata}
                qa_meta = self.annotator.annotate_node(
                    node_payload,
                    axtree=str(getattr(root_obs, "axtree_object", "") or getattr(root_obs, "ax_tree_text", "") or ""),
                    dom=root_obs.html or "",
                )
                graph.nodes[root_id].metadata.update(qa_meta)
                self._record_timing("annotate.node", ann_start)
            except Exception as exc:
                logger.warning("Annotation failed for root node: %s", exc)
        persist_start = time.perf_counter()
        self._artifact_writer.persist_node(root_id, graph.nodes[root_id], root_obs)
        self._record_timing("persist.node", persist_start)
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
        frontier = deque([nid for nid in frontier_node_ids if nid in graph.nodes])
        with nullcontext():
            try:
                if self.concurrency > 1:
                    self._explore_parallel(graph, allowed_host, list(frontier))
                else:
                    while frontier and len(graph.nodes) < self.max_nodes and not self._stop_event.is_set():
                        node_id = frontier.popleft()
                        node = graph.nodes[node_id]
                        children = self._explore_node(graph, node, allowed_host, driver=self.driver)
                        frontier.extend(children)
            except KeyboardInterrupt:
                self._stop_event.set()
                self._interrupted = True
                logger.warning("Seeded exploration interrupted; partial graph will be flushed.")
            finally:
                logger.info("Finished exploration: %d nodes, %d edges", len(graph.nodes), len(graph.edges))
                self._save_selection_state()
                self._log_timing_summary()
                self._log_replay_summary()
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

    def _explore_sequential(self, graph: ReplayGraph, allowed_host: str, root_id: int) -> None:
        frontier = deque([root_id])
        try:
            while frontier and len(graph.nodes) < self.max_nodes and not self._stop_event.is_set():
                node_id = frontier.popleft()
                node = graph.nodes[node_id]
                children = self._explore_node(graph, node, allowed_host, driver=self.driver)
                frontier.extend(children)
        except KeyboardInterrupt:
            self._stop_event.set()
            self._interrupted = True
            logger.warning("Sequential exploration interrupted; partial graph will be flushed.")

    def _explore_parallel(self, graph: ReplayGraph, allowed_host: str, frontier_node_ids: List[int]) -> None:
        frontier: queue.Queue = queue.Queue()
        for node_id in frontier_node_ids:
            if node_id in graph.nodes:
                frontier.put(node_id)
        if frontier.empty():
            return

        def worker():
            logger.info("Worker started thread=%s", self._thread_label())
            driver = self._get_driver()
            while not self._stop_event.is_set():
                try:
                    node_id = frontier.get(timeout=0.2)
                except queue.Empty:
                    if self._stop_event.is_set() and frontier.empty():
                        break
                    continue
                try:
                    if self._stop_event.is_set():
                        continue
                    node = graph.nodes.get(node_id)
                    if node is None:
                        continue
                    children = self._explore_node(graph, node, allowed_host, driver=driver)
                    for cid in children:
                        frontier.put(cid)
                finally:
                    frontier.task_done()
            logger.info("Worker exiting thread=%s", self._thread_label())

        workers = []
        try:
            for i in range(self.concurrency):
                t = threading.Thread(target=worker, name=f"explore-worker-{i}", daemon=True)
                t.start()
                workers.append(t)

            frontier.join()
        except KeyboardInterrupt:
            self._stop_event.set()
            self._interrupted = True
            logger.warning("Parallel exploration interrupted; draining queue and stopping workers.")
        finally:
            self._stop_event.set()
            # Drain any remaining tasks to unblock joiners.
            while not frontier.empty():
                try:
                    frontier.get_nowait()
                    frontier.task_done()
                except queue.Empty:
                    break
            for t in workers:
                t.join(timeout=1.0)

    def _explore_node(self, graph: ReplayGraph, node, allowed_host: str, driver) -> List[int]:
        if self._stop_event.is_set() or node.depth >= self.max_depth:
            return []

        node_start = time.perf_counter()
        page_obs = self._restore_node(node, driver)
        if page_obs is None:
            logger.warning("Skipping node_id=%s due to replay failure; no fallback restore.", node.node_id)
            self._record_timing("explore_node.total", node_start)
            return []
        with self._state_lock:
            self.visit_counts[canonicalize_url(page_obs.url)] += 1
        # Refresh parent snapshot so action_from_parent aligns with this observation's AXTree.
        persist_start = time.perf_counter()
        self._artifact_writer.persist_node(node.node_id, node, page_obs)
        self._record_timing("persist.parent_snapshot", persist_start)
        logger.info("Exploring node_id=%d depth=%d url=%s thread=%s", node.node_id, node.depth, node.url, self._thread_label())
        logger.info("Page HTML length: %d thread=%s", len(page_obs.html or ""), self._thread_label())

        interactions = self._collect_interactions(node, page_obs)
        if len(interactions) == 0:
            self._dump_debug_html(node, page_obs)
            self._record_timing("explore_node.total", node_start)
            return []

        ranked = self._rank_and_sample(
            node,
            interactions,
            getattr(page_obs, "ax_tree_text", None),
            ax_nodes=getattr(page_obs, "ax_nodes", None),
        )
        children: List[int] = []
        taken = 0
        for interaction in ranked:
            if self._stop_event.is_set():
                break
            if taken >= self.per_page:
                break
            child_id = self._execute_and_record(graph, node, interaction, allowed_host, driver=driver)
            if child_id is not None:
                children.append(child_id)
                taken += 1
            if len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
                break

        try:
            restore_start = time.perf_counter()
            driver.restore(node.url, node.storage_state)
            self._record_timing("driver.restore", restore_start)
        except Exception:
            pass
        self._record_timing("explore_node.total", node_start)
        return children

    def _restore_node(self, node, driver):
        replay_actions = []
        replay_root_url = None
        if isinstance(getattr(node, "metadata", None), dict):
            replay_actions = list(node.metadata.get("replay_actions") or [])
            replay_root_url = node.metadata.get("replay_root_url")
        if replay_actions:
            self._record_replay_stat("attempted")
            base_url = replay_root_url or node.url
            try:
                restore_start = time.perf_counter()
                driver.restore(base_url, node.storage_state)
                if hasattr(driver, "replay_actions"):
                    replay_start = time.perf_counter()
                    obs = driver.replay_actions(replay_actions)
                    self._record_timing("replay_actions", replay_start)
                    self._record_timing("restore.replay_base", restore_start)
                    self._record_replay_stat("succeeded")
                    expected = getattr(node, "dom_hash", None)
                    observed = None
                    matched = None
                    if expected:
                        try:
                            observed = self._fingerprint_obs(obs)
                            matched = observed == expected
                        except Exception:
                            observed = None
                    if matched is False:
                        self._record_replay_stat("mismatched")
                        logger.warning(
                            "Replay restored to different state node=%s url=%s expected=%s observed=%s thread=%s",
                            getattr(node, "node_id", None),
                            getattr(node, "url", ""),
                            expected,
                            observed,
                            self._thread_label(),
                        )
                    self._dump_restore_debug(node, replay_actions, obs, expected, observed, matched)
                    with self._state_lock:
                        if isinstance(getattr(node, "metadata", None), dict):
                            node.metadata["replay_dom_match"] = matched
                            node.metadata["replay_restored_url"] = getattr(obs, "url", "")
                            node.metadata["replay_actions_count"] = len(replay_actions)
                    return obs
                self._record_replay_stat("skipped")
                logger.warning("Driver lacks replay_actions; skipping replay for node=%s", getattr(node, "node_id", None))
            except Exception as exc:
                self._record_replay_stat("failed")
                logger.warning(
                    "Replay failed for node=%s url=%s: %s",
                    getattr(node, "node_id", None),
                    getattr(node, "url", ""),
                    exc,
                )
            return None
        self._record_replay_stat("direct")
        restore_start = time.perf_counter()
        obs = driver.restore(node.url, node.storage_state)
        self._record_timing("restore.direct", restore_start)
        return obs

    def _dump_restore_debug(self, node, replay_actions, obs, expected, observed, matched) -> None:
        if not self.node_output_dir:
            return
        node_id = getattr(node, "node_id", None)
        node_dir = self.node_output_dir / f"node_{node_id}"
        try:
            node_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            return
        actions_path = node_dir / "restore_actions.json"
        axtree_path = node_dir / "restore_axtree.txt"
        expected_path = node_dir / "restore_expected_axtree.txt"
        diff_path = node_dir / "restore_axtree_diff.txt"
        try:
            actions_path.write_text(json.dumps(replay_actions, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        expected_text = ""
        expected_meta_path = None
        if self._expected_node_dir:
            candidate = self._expected_node_dir / f"node_{node_id}" / "meta.json"
            if candidate.exists():
                expected_meta_path = candidate
        if expected_meta_path is None:
            expected_meta_path = node_dir / "meta.json"
        try:
            if expected_meta_path.exists():
                meta = json.loads(expected_meta_path.read_text(encoding="utf-8"))
                expected_text = meta.get("ax_tree_text") or ""
        except Exception:
            expected_text = ""
        try:
            if expected_text:
                expected_path.write_text(expected_text, encoding="utf-8")
        except Exception:
            pass
        observed_text = ""
        try:
            observed_text = getattr(obs, "ax_tree_text", "") or ""
            if observed_text:
                axtree_path.write_text(observed_text, encoding="utf-8")
        except Exception:
            pass
        try:
            if expected_text and observed_text:
                diff = difflib.unified_diff(
                    expected_text.splitlines(),
                    observed_text.splitlines(),
                    lineterm="",
                )
                diff_path.write_text("\n".join(diff), encoding="utf-8")
        except Exception:
            pass
        payload = {
            "node_id": node_id,
            "url": getattr(node, "url", ""),
            "restored_url": getattr(obs, "url", ""),
            "matched": matched,
            "actions_path": str(actions_path),
            "expected_axtree_path": str(expected_path) if expected_text else "",
            "observed_axtree_path": str(axtree_path) if observed_text else "",
            "axtree_diff_path": str(diff_path) if (expected_text and observed_text) else "",
            "actions_count": len(replay_actions) if isinstance(replay_actions, list) else 0,
            "expected_meta_path": str(expected_meta_path) if expected_text else "",
            "thread": self._thread_label(),
        }
        try:
            with self._state_lock:
                with self._restore_debug_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _mark_unclickable(self, url: str, interaction: Interaction):
        spec = ActionSpec.from_interaction(interaction)
        h = (canonicalize_url(url), spec.to_edge_label())
        with self._state_lock:
            self.unclickable_hashes.add(h)
            sem = self._semantic_key(url, spec.action_type, interaction.description or spec.raw_description or "")
            if sem:
                self.unclickable_semantics.add(sem)

    def _mark_explored(self, url: str, spec: ActionSpec):
        h = (canonicalize_url(url), spec.to_edge_label())
        with self._state_lock:
            self.explored_hashes.add(h)
            sem = self._semantic_key(url, spec.action_type, spec.raw_description or "")
            if sem:
                self.explored_semantics.add(sem)

    def _collect_interactions(self, node, page_obs) -> List[Interaction]:
        start = time.perf_counter()
        interactions = extract_interactions_ax(
            getattr(page_obs, "ax_nodes", None),
            html=getattr(page_obs, "html", None),
            max_candidates=self.per_page * 4,
        )
        interactions = interactions or []
        if self.require_ax_id:
            ax_nodes = getattr(page_obs, "ax_nodes", None)
            before = len(interactions)
            interactions = [i for i in interactions if i.ax_id]
            if ax_nodes:
                logger.info("Filtered interactions by ax_id: %d -> %d", before, len(interactions))
            else:
                logger.warning("AX nodes missing; require_ax_id=True removed all interactions: %d -> %d", before, len(interactions))
        interactions = [i for i in interactions if getattr(i, "action_type", None) in ("click", "type")]
        current_url = canonicalize_url(getattr(page_obs, "url", None) or node.url)
        interactions = self._filter_interactions_by_phase(
            interactions,
            current_url,
            axtree_text=getattr(page_obs, "ax_tree_text", None),
        )
        logger.info(
            "Found %d interactions (top %d) node=%s url=%s thread=%s",
            len(interactions),
            self.per_page * 4,
            getattr(node, "node_id", None),
            getattr(node, "url", ""),
            self._thread_label(),
        )
        self._record_timing("collect_interactions", start)
        return interactions

    def _rank_and_sample(
        self,
        node,
        interactions: List[Interaction],
        axtree_text: Optional[str] = None,
        ax_nodes: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Interaction]:
        start = time.perf_counter()
        # Drop semantically repeated interactions on the same URL (fallback to original if all filtered).
        filtered = []
        with self._state_lock:
            explored_sem = set(self.explored_semantics)
            unclickable_sem = set(self.unclickable_semantics)
        for inter in interactions:
            sem = self._semantic_key(node.url, inter.action_type, inter.description or "")
            if sem and (sem in explored_sem or sem in unclickable_sem):
                continue
            filtered.append(inter)
        if filtered:
            interactions = filtered
        # Deduplicate candidates to avoid repeated LLM calls on identical interactions.
        deduped = []
        seen = set()
        for inter in interactions:
            key = (
                getattr(inter, "action_type", ""),
                getattr(inter, "ax_id", "") or "",
                getattr(inter, "selector", "") or "",
                getattr(inter, "target_url", "") or "",
                getattr(inter, "description", "") or getattr(inter, "raw_description", "") or "",
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(inter)
        interactions = deduped
        if interactions:
            sample = interactions[:5]
            sample_str = "; ".join(
                f"{getattr(i,'action_type','')} id={getattr(i,'ax_id','')} tgt={getattr(i,'target_url','')} desc={getattr(i,'description','')}"
                for i in sample
            )
            logger.info(
                "Ranking %d interactions (node=%s url=%s) thread=%s. Sample: %s",
                len(interactions),
                getattr(node, "node_id", None),
                getattr(node, "url", ""),
                self._thread_label(),
                sample_str,
            )

        selection_context = self._snapshot_selection_context(node, axtree_text)
        if ax_nodes:
            selection_context["ax_nodes"] = ax_nodes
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
        try:
            if hasattr(self.policy, "last_categories") and self.policy.last_categories:
                missing = []
                for idx in list(self.policy.last_categories.keys()):
                    if not (0 <= int(idx) < len(interactions)):
                        missing.append(idx)
                if missing:
                    logger.info("LLM selections out of range (post-filter): %s", missing)
        except Exception:
            pass
        # record category info if available
        categories = getattr(self.policy, "last_categories", None)
        if categories:
            try:
                node.metadata["llm_categories"] = {int(k): str(v) for k, v in categories.items()}
            except Exception:
                pass
        self._record_timing("rank_and_sample", start)
        return ranked

    def _execute_and_record(self, graph: ReplayGraph, node, interaction: Interaction, allowed_host: str, driver=None) -> Optional[int]:
        driver = driver or self._get_driver()
        if self._stop_event.is_set():
            return None
        if self.require_ax_id and not interaction.ax_id:
            logger.info(
                "    Skipping action without ax_id (require_ax_id=True): type=%s desc=%s target_url=%s",
                getattr(interaction, "action_type", ""),
                getattr(interaction, "description", ""),
                getattr(interaction, "target_url", ""),
            )
            return None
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

        spec = ActionSpec.from_interaction(interaction)
        logger.info("  Action: %s -> %s thread=%s", spec.raw_description, spec.target_url, self._thread_label())
        act_start = time.perf_counter()
        next_obs = driver.act(interaction, text_value=interaction.text_hint)
        self._record_timing("driver.act", act_start)
        logger.info("    Visited url=%s thread=%s", next_obs.url, self._thread_label())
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
        next_dom = self._fingerprint_obs(next_obs)
        self._record_timing("fingerprint", fp_start)
        should_skip = False
        with self._state_lock:
            if self._stop_event.is_set() or len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
                return None
            dedup_start = time.perf_counter()
            should_skip = self.deduper.should_skip(next_obs.url, next_dom)
            if not should_skip:
                self.deduper.mark(next_obs.url, next_dom)
            self._record_timing("dedup", dedup_start)
        if should_skip:
            logger.info("    Skipping (dedup) url=%s", next_obs.url)
            self._mark_unclickable(node.url, interaction)
            return None
        child_trace = node.trace + [spec.raw_description or spec.label]
        action_template = spec.to_template()
        edge_label = spec.to_edge_label()
        add_start = time.perf_counter()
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
                    "xpath": interaction.xpath,
                    "action_type": spec.action_type,
                    "target_url": spec.target_url,
                    "ax_id_parent": spec.ax_id,
                    "action_desc_parent": interaction.description or spec.raw_description,
                    "action_template_parent": action_template,
                    "ax_nodes_count": len(getattr(next_obs, "ax_nodes", []) or []),
                    "qa": [],
                },
            )
            edge_idx = len(graph.edges) - 1
            if len(graph.nodes) >= self.max_nodes:
                self._stop_event.set()
        self._record_timing("graph.add_node", add_start)
        if self.annotator:
            ann_start = time.perf_counter()
            self._annotate_child(graph, child_id, node, interaction, next_obs, action_template, edge_idx=edge_idx)
            self._record_timing("annotate.edge", ann_start)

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
                            "xpath": interaction.xpath,
                            "target_url": spec.target_url,
                        }
                    )
        except Exception:
            pass

        persist_start = time.perf_counter()
        self._artifact_writer.persist_node(child_id, graph.nodes[child_id], next_obs)
        self._record_timing("persist.node", persist_start)
        self._mark_explored(node.url, spec)
        return child_id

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
        canon = canonicalize_url(getattr(obs, "url", ""))
        base_hash = None
        try:
            if self._fingerprint_fn:
                base_hash = self._fingerprint_fn(obs)
            else:
                base_hash = fingerprint_dom(getattr(obs, "html", "") or "")
        except Exception:
            base_hash = fingerprint_dom(getattr(obs, "html", "") or "")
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
                    self.explored_semantics = set(tuple(x) for x in data.get("explored_semantics", []))
                    self.unclickable_semantics = set(tuple(x) for x in data.get("unclickable_semantics", []))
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
                    "explored_semantics": list(self.explored_semantics),
                    "unclickable_semantics": list(self.unclickable_semantics),
                }
            self.selection_state_path.parent.mkdir(parents=True, exist_ok=True)
            self.selection_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Saved selection state to %s", self.selection_state_path)
        except Exception as exc:
            logger.warning("Failed to save selection state: %s", exc)

    @staticmethod
    def _semantic_key(url: str, action_type: str, description: str) -> Optional[tuple[str, str]]:
        desc = normalize_text(description or "").lower().strip()
        if not desc:
            return None
        return (canonicalize_url(url), f"{action_type}:{desc}")

    def _warm_deduper(self, graph: ReplayGraph) -> None:
        with self._state_lock:
            for node in graph.nodes.values():
                try:
                    self.deduper.mark(node.url, node.dom_hash)
                except Exception:
                    continue
