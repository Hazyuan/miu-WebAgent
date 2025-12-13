from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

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

    def _build_env(self, start_url: str):
        import gymnasium as gym  # type: ignore
        import browsergym.core  # type: ignore  # noqa: F401
        from browsergym.core.task import OpenEndedTask

        # Monkeypatch OpenEndedTask.setup to use configurable navigation timeout.
        def _patched_setup(self, page):
            page.goto(self.start_url, timeout=self._nav_timeout_ms)
            return self.goal, {}

        OpenEndedTask._nav_timeout_ms = self.nav_timeout_ms
        OpenEndedTask.setup = _patched_setup

        task_kwargs = dict(self.env_kwargs.pop("task_kwargs", {}))
        merged_task_kwargs = {"start_url": start_url, **task_kwargs}
        merged_env_kwargs = dict(self.env_kwargs)
        if self.storage_state_path:
            ctx_kwargs = dict(merged_env_kwargs.get("pw_context_kwargs", {}))
            ctx_kwargs["storage_state"] = self.storage_state_path
            merged_env_kwargs["pw_context_kwargs"] = ctx_kwargs
        env = gym.make(
            "browsergym/openended",
            headless=self.headless,
            task_kwargs=merged_task_kwargs,
            **merged_env_kwargs,
        )
        return env

    def reset(self, start_url: str) -> Observation:
        if self.env:
            self.close()
        self.env = self._build_env(start_url)
        obs, info = self.env.reset()
        return self._extract_observation(obs, info, start_url)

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
        current_url = info.get("page_url") or info.get("url") or ""
        return self._extract_observation(obs, info, current_url)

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
        if isinstance(obs, dict):
            html = obs.get("page_html") or obs.get("html") or ""
        html = html or info.get("page_html") or ""
        url = info.get("page_url") or info.get("url") or fallback_url
        return Observation(url=url, html=html, storage_state=info.get("storage_state"))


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
