from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from ..core import Observation

logger = logging.getLogger(__name__)


def default_action_adapter(interaction, text_value: Optional[str] = None) -> Optional[str]:
    """
    Convert an Interaction into a BrowserGym HighLevelActionSet string.
    Returns None when a bid/target is missing (caller should skip).
    """
    bid = getattr(interaction, "ax_id", None)
    if interaction.action_type == "click":
        return f"click('{bid}')" if bid else "report_infeasible('missing bid')"
    if interaction.action_type == "type":
        if not bid:
            return "report_infeasible('missing bid')"
        text = text_value or interaction.text_hint or ""
        safe_text = repr(text)
        return f"fill('{bid}', {safe_text})"
    if interaction.action_type == "navigate":
        if not getattr(interaction, "target_url", None):
            return None
        safe_url = repr(interaction.target_url)
        return f"goto({safe_url})"
    return None


class BrowserGymRunner:
    """
    Thin wrapper over BrowserGym openended env for outward exploration.
    If BrowserGym is not installed, import will fail at runtime (lazy import).
    """

    def __init__(
        self,
        headless: bool = True,
        action_adapter: Callable[[Any, Optional[str]], Optional[str]] = default_action_adapter,
        env_kwargs: Optional[dict] = None,
        storage_state_path: Optional[str] = None,
        nav_timeout_ms: int = 30000,
    ):
        self.env = None
        self.headless = headless
        self.env_kwargs = env_kwargs or {}
        self.action_adapter = action_adapter
        self.storage_state_path = storage_state_path
        self.nav_timeout_ms = nav_timeout_ms
        self._last_url: Optional[str] = None

    def _build_env(self, start_url: str):
        from browsergym.core.env import BrowserEnv  # type: ignore
        from browsergym.core.task import AbstractBrowserTask  # type: ignore
        from browsergym.core.action.highlevel import HighLevelActionSet  # type: ignore

        class _StartUrlTask(AbstractBrowserTask):
            def __init__(self, seed: int):
                super().__init__(seed)
                self.start_url = start_url
                self.timeout = self._nav_timeout_ms  # type: ignore[attr-defined]

            def setup(self, page):
                page.goto(self.start_url, timeout=self._nav_timeout_ms)  # type: ignore[attr-defined]
                return "", {}

            def validate(self, page, chat_messages):
                return 0.0, False, "", {}

        _StartUrlTask._nav_timeout_ms = self.nav_timeout_ms  # type: ignore[attr-defined]

        merged_env_kwargs = dict(self.env_kwargs)
        merged_env_kwargs.setdefault("use_raw_page_output", False)
        merged_env_kwargs.setdefault("tags_to_mark", "all")
        merged_env_kwargs.setdefault("pre_observation_delay", 0.5)
        merged_env_kwargs.setdefault("action_mapping", HighLevelActionSet().to_python_code)
        merged_env_kwargs.setdefault("headless", self.headless)
        if self.storage_state_path:
            ctx_kwargs = dict(merged_env_kwargs.get("pw_context_kwargs", {}))
            ctx_kwargs["storage_state"] = self.storage_state_path
            merged_env_kwargs["pw_context_kwargs"] = ctx_kwargs

        env = BrowserEnv(task_entrypoint=_StartUrlTask, task_kwargs={}, **merged_env_kwargs)
        return env

    def reset(self, start_url: str) -> Observation:
        if self.env:
            self.close()
        self.env = self._build_env(start_url)
        obs, info = self.env.reset()
        observation = self._extract_observation(obs, info, start_url)
        self._last_url = observation.url
        return observation

    def restore(self, url: str, storage_state: Optional[Any] = None) -> Observation:
        """
        Start a fresh env at the given URL. BrowserGym openended supports start_url.
        Storage state can be added to env kwargs if you have cookie context.
        """
        if storage_state is not None:
            # user can override env_kwargs to pass storage_state; we keep it simple here
            self.env_kwargs["storage_state"] = storage_state
        return self.reset(url)

    def act(self, interaction, text_value: Optional[str] = None) -> Observation:
        if not self.env:
            raise RuntimeError("Environment not initialized, call reset() first.")
        action = self.action_adapter(interaction, text_value)
        if not action:
            logger.warning("Skipping action due to missing mapping: %s", getattr(interaction, "description", ""))
            obs = self.env._get_obs()
            info = {}
            observation = self._extract_observation(obs, info, getattr(interaction, "target_url", "") or self._last_url or "")
            self._last_url = observation.url
            return observation
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        if done:
            logger.info("Episode finished; resetting to last URL.")
            self.env.reset()
        if isinstance(info, dict) and info.get("last_action_error"):
            logger.warning("Last action error: %s", info.get("last_action_error"))
        # try to use info url; fallback to obs url or last known or target_url
        fallback_url = (
            info.get("page_url")
            or info.get("url")
            or (obs.get("url") if isinstance(obs, dict) else None)
            or getattr(interaction, "target_url", None)
            or self._last_url
            or ""
        )
        observation = self._extract_observation(obs, info, fallback_url)
        self._last_url = observation.url
        return observation

    def close(self):
        if self.env:
            try:
                self.env.close()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to close env: %s", exc)
            self.env = None

    def _extract_observation(self, obs: Any, info: dict, fallback_url: str) -> Observation:
        html = ""
        page_url = ""
        axtree_object = None
        extra_props = None
        if isinstance(obs, dict):
            html = (
                obs.get("page_html")
                or obs.get("html")
                or obs.get("raw_html")
                or ""
            )
            page_url = obs.get("url") or ""
            axtree_object = obs.get("axtree_object")
            extra_props = obs.get("extra_element_properties")

        if not html and self.env is not None:
            try:
                html = self.env.page.content()
                page_url = page_url or getattr(self.env.page, "url", "") or ""
            except Exception:
                html = html

        ax_nodes, ax_tree_text, merged_props = self._build_ax_from_bg(axtree_object, extra_props)
        extra_props = merged_props

        url = page_url or info.get("page_url") or info.get("url") or fallback_url
        return Observation.build(
            url=url,
            html=html,
            ax_nodes=ax_nodes,
            ax_tree_text=ax_tree_text,
            extra_props=extra_props,
            axtree_object=axtree_object,
            storage_state=info.get("storage_state") if isinstance(info, dict) else None,
        )

    @staticmethod
    def _build_ax_from_bg(axtree_object: Any, extra_props: Optional[dict]) -> tuple[Optional[list], Optional[str], Optional[dict]]:
        """
        Convert BrowserGym axtree_object + extra_element_properties into ax_nodes + tree text.
        """
        if not axtree_object or "nodes" not in axtree_object:
            return None, None, extra_props

        nodes_raw = axtree_object.get("nodes", [])
        props = {}
        if extra_props:
            for bid, payload in extra_props.items():
                props[str(bid)] = dict(payload)

        ax_nodes = []
        node_index = {n.get("nodeId"): n for n in nodes_raw}

        def _get_child_ids(node):
            try:
                return node.get("childIds", [])
            except Exception:
                return []

        def _node_label(nid: str, node: dict) -> str:
            role = node.get("role", {}).get("value")
            name = node.get("name", {}).get("value", "")
            bid = node.get("browsergym_id") or ""
            label = f"[{nid}] {role} '{name}'".strip()
            if bid:
                label += f" bid={bid}"
            return label

        def _dfs(nid: str, depth: int) -> list[str]:
            node = node_index.get(nid, {})
            lines = []
            label = _node_label(nid, node)
            lines.append("\t" * depth + label)
            for child in _get_child_ids(node):
                lines.extend(_dfs(child, depth + 1))
            return lines

        for n in nodes_raw:
            nid = str(n.get("nodeId"))
            bid = n.get("browsergym_id")
            role = n.get("role", {}).get("value")
            name = n.get("name", {}).get("value", "")
            backend_id = n.get("backendDOMNodeId")
            union_bound = None
            if bid and props and str(bid) in props:
                union_bound = props[str(bid)].get("bbox")
            ax_nodes.append(
                {
                    "id": bid or nid,
                    "node_id": nid,
                    "bid": bid,
                    "role": role,
                    "name": name,
                    "backend_id": backend_id,
                    "union_bound": union_bound,
                }
            )
            if bid:
                merged = props.setdefault(str(bid), {})
                merged.setdefault("role", role)
                merged.setdefault("name", name)
                merged.setdefault("text", name)
                merged.setdefault("backend_id", backend_id)
                if union_bound is not None:
                    merged.setdefault("bbox", union_bound)

        root_id = str(nodes_raw[0].get("nodeId")) if nodes_raw else None
        lines = _dfs(root_id, 0) if root_id else []
        ax_tree_text = "\n".join(lines) if lines else None
        return ax_nodes, ax_tree_text or None, props or extra_props
