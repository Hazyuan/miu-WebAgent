from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, List

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    url: str
    html: str
    ax_nodes: Optional[List[dict]] = None
    storage_state: Optional[Any] = None


def default_action_adapter(interaction, text_value: Optional[str] = None) -> dict:
    """
    Convert an Interaction into a BrowserGym-compatible action.
    This follows the openended task schema: see BrowserGym docs if you need to adapt.
    """
    if interaction.action_type == "click":
        return {
            "action": "click",
            "selector": interaction.selector,
        }
    if interaction.action_type == "type":
        return {
            "action": "fill",
            "selector": interaction.selector,
            "text": text_value or interaction.text_hint or "",
        }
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
        merged_env_kwargs.setdefault("use_raw_page_output", True)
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
        # try to use info url; fallback to obs url or last known or target_url
        fallback_url = (
            info.get("page_url")
            or info.get("url")
            or (obs.get("url") if isinstance(obs, dict) else None)
            or interaction.target_url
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
        if isinstance(obs, dict):
            page_obj = obs.get("page")
            if page_obj is not None:
                try:
                    html = page_obj.content()
                    page_url = page_obj.url
                except Exception:
                    html = ""
                    page_url = None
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
                except Exception:
                    ax_nodes = None
            html = html or (
                obs.get("page_html")
                or obs.get("html")
                or obs.get("raw_html")
                or obs.get("dom_snapshot")
                or ""
            )
        else:
            page_url = None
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
        return Observation(url=url, html=html, ax_nodes=ax_nodes, storage_state=info.get("storage_state"))


class HttpFetcher:
    """
    Lightweight driver that uses HTTP GET requests to navigate between pages.
    Useful for fast graph building when full BrowserGym is unavailable.
    """

    def __init__(self, timeout: float = 10.0, storage_state: Optional[str] = None):
        import httpx  # lazy import

        self.client = httpx.Client(follow_redirects=True, timeout=timeout)
        if storage_state:
            self._load_storage_state(storage_state)
        self.current_url: Optional[str] = None

    def reset(self, start_url: str) -> Observation:
        return self._fetch(start_url)

    def restore(self, url: str, storage_state: Optional[Any] = None) -> Observation:
        return self._fetch(url)

    def act(self, interaction, text_value: Optional[str] = None) -> Observation:
        target = interaction.target_url or self.current_url
        if not target:
            raise ValueError("Interaction missing target_url for HTTP navigation")
        return self._fetch(target)

    def close(self):
        self.client.close()

    def _fetch(self, url: str) -> Observation:
        resp = self.client.get(url)
        self.current_url = str(resp.url)
        return Observation(url=str(resp.url), html=resp.text)

    def _load_storage_state(self, path: str) -> None:
        """
        Load Playwright storage_state cookies into the HTTP client.
        """
        import json

        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        cookies = state.get("cookies", [])
        for cookie in cookies:
            domain = cookie.get("domain", "").lstrip(".")
            self.client.cookies.set(
                cookie.get("name", ""),
                cookie.get("value", ""),
                domain=domain or None,
                path=cookie.get("path", "/"),
            )
