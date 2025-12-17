from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from ..core import Observation, format_ax_tree

logger = logging.getLogger(__name__)


def default_action_adapter(interaction, text_value: Optional[str] = None) -> dict:
    """
    Convert an Interaction into a BrowserGym-compatible action.
    If ax_id/bid is available, emit a HighLevelActionSet string (click('id'), fill('id',"text")).
    Otherwise fall back to dict schema.
    """
    bid = getattr(interaction, "ax_id", None)
    if interaction.action_type == "click":
        if bid:
            return f"click('{bid}')"
        return {"action": "click", "selector": interaction.selector}
    if interaction.action_type == "type":
        text = text_value or interaction.text_hint or ""
        if bid:
            return f"fill('{bid}', \"{text}\")"
        return {"action": "fill", "selector": interaction.selector, "text": text}
    if interaction.action_type == "navigate":
        return {
            "action": "navigate",
            "url": interaction.target_url,
        }
    raise ValueError(f"Unknown action_type {interaction.action_type}")


class BrowserGymRunner:
    """
    Thin wrapper over BrowserGym openended env for outward exploration.
    If BrowserGym is not installed, import will fail at runtime (lazy import).
    """

    def __init__(
        self,
        headless: bool = True,
        action_adapter: Callable[[Any, Optional[str]], dict] = default_action_adapter,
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

    @staticmethod
    def _extract_observation(obs: Any, info: dict, fallback_url: str) -> Observation:
        html = ""
        ax_nodes = None
        ax_tree_text = None
        axtree_object = None
        extra_props = None
        page_url = None
        if isinstance(obs, dict):
            page_obj = obs.get("page")
            if page_obj is not None:
                try:
                    html = page_obj.content()
                    page_url = page_obj.url
                except Exception:
                    html = ""
                try:
                    snap = page_obj.accessibility.snapshot(root=None, interesting_only=False)
                    # flatten to list with synthetic ids similar to Playwright driver
                    flat = []

                    def _walk(node, idx_iter):
                        nid = next(idx_iter)
                        flat.append({"id": nid, "name": node.get("name"), "role": node.get("role")})
                        for child in node.get("children", []) or []:
                            _walk(child, idx_iter)

                    if snap:
                        _walk(snap, iter(range(1_000_000)))
                        ax_nodes = flat
                        ax_tree_text = format_ax_tree(flat)
                except Exception:
                    ax_nodes = None
            html = html or (
                obs.get("page_html")
                or obs.get("html")
                or obs.get("raw_html")
                or obs.get("dom_snapshot")
                or ""
            )
        if isinstance(obs, dict):
            axtree_object = obs.get("axtree_object")
            extra_props = obs.get("extra_element_properties")
        html = html or info.get("page_html") or info.get("raw_html") or info.get("dom_snapshot") or ""
        url = (
            page_url
            or info.get("page_url")
            or info.get("url")
            or (obs.get("url") if isinstance(obs, dict) else None)
            or fallback_url
        )
        if ax_nodes is None and isinstance(info, dict):
            ax_nodes = (
                info.get("accessibility_tree")
                or info.get("ax_tree")
                or info.get("ax_nodes")
                or info.get("obs_nodes_info")
            )
        if ax_tree_text is None and ax_nodes:
            ax_tree_text = format_ax_tree(ax_nodes)
        if axtree_object is None and isinstance(info, dict):
            axtree_object = info.get("axtree_object")
        if extra_props is None and isinstance(info, dict):
            extra_props = info.get("extra_element_properties")
        return Observation.build(
            url=url,
            html=html,
            ax_nodes=ax_nodes,
            ax_tree_text=ax_tree_text,
            extra_props=extra_props,
            axtree_object=axtree_object,
            storage_state=info.get("storage_state") if isinstance(info, dict) else None,
        )
