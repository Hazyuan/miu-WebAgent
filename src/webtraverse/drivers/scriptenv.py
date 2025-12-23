from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from ..core import Observation
from ..core.accessibility import strip_url_from_ax_tree

logger = logging.getLogger(__name__)


def _parse_ax_nodes_from_text(ax_tree_text: str) -> list[dict[str, Any]]:
    """Parse nodes directly from ax_tree_text lines to keep ids aligned with the tree text."""
    nodes = []
    pattern = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+'([^']*)'")
    for line in (ax_tree_text or "").splitlines():
        lower = line.lower()
        if "this tab contains invalid data" in lower or "the information in this tab has been changed" in lower:
            continue
        m = pattern.match(line.strip())
        if not m:
            continue
        node_id, role, name = m.group(1), m.group(2), m.group(3)
        nodes.append({"id": node_id, "role": role, "name": name, "text": line})
    return nodes


def _parse_ax_nodes_from_meta(obs_nodes_info: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Convert ScriptBrowserEnv obs_nodes_info into a lightweight list of nodes with id/role/name.
    If no explicit id can be parsed, id=None (no fallback).
    """
    nodes = []
    pattern = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+'([^']*)'")
    for _, meta in obs_nodes_info.items():
        text = meta.get("text", "") or ""
        lower = text.lower()
        if "this tab contains invalid data" in lower or "the information in this tab has been changed" in lower:
            continue
        role = name = None
        parsed_id = None
        match = pattern.match(text.strip())
        if match:
            parsed_id = match.group(1)
            role = match.group(2)
            name = match.group(3)
        nodes.append(
            {
                "id": parsed_id,
                "role": role,
                "name": name,
                "text": text,
                "backend_id": meta.get("backend_id"),
                "union_bound": meta.get("union_bound"),
            }
        )
    return nodes


def _strip_invalid_warning(text: str) -> str:
    if not text:
        return text
    lines = []
    for line in text.splitlines():
        lower = line.lower()
        if "this tab contains invalid data" in lower or "the information in this tab has been changed" in lower:
            continue
        lines.append(line)
    return "\n".join(lines)


class ScriptEnvDriver:
    """
    Playwright-based driver using SynthAgent's ScriptBrowserEnv to capture rich AXTree + bounds.
    """

    def __init__(
        self,
        headless: bool = True,
        storage_state: Optional[str] = None,
        viewport_size: Optional[dict[str, int]] = None,
        sleep_after_action: float = 0.5,
        timeout_ms: int = 120000,
        nav_retries: int = 2,
        include_url_in_axtree: bool = False,
    ):
        self.headless = headless
        self.storage_state = storage_state
        self.viewport_size = viewport_size or {"width": 1280, "height": 720}
        self.sleep_after_action = sleep_after_action
        self.timeout_ms = timeout_ms
        self.nav_retries = nav_retries
        self.include_url_in_axtree = include_url_in_axtree
        self.env = None
        self._config_file: Optional[Path] = None
        self._last_url: Optional[str] = None

    def _lazy_imports(self):
        try:
            from ..browser_env.envs import ScriptBrowserEnv  # type: ignore
            from ..browser_env.actions import (
                create_goto_url_action,
                create_id_based_action,
            )  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ImportError(
                "ScriptEnvDriver requires optional deps (beartype, gymnasium, numpy). Install them before use."
            ) from exc
        return ScriptBrowserEnv, create_goto_url_action, create_id_based_action

    def _build_env(self, start_url: str):
        ScriptBrowserEnv, _, _ = self._lazy_imports()
        env = ScriptBrowserEnv(
            headless=self.headless,
            slow_mo=0,
            observation_type="accessibility_tree",
            current_viewport_only=True,
            viewport_size=self.viewport_size,
            sleep_after_execution=self.sleep_after_action,
            timeout_ms=self.timeout_ms,
            nav_retries=self.nav_retries,
        )

        cfg = {"start_url": start_url}
        if self.storage_state:
            cfg["storage_state"] = self.storage_state

        with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="w", encoding="utf-8") as tmp:
            json.dump(cfg, tmp)
            tmp_path = Path(tmp.name)
        self._config_file = tmp_path

        obs, info = env.reset(options={"config_file": str(tmp_path)})
        return env, obs, info

    def _capture_observation(self, obs: dict, info: dict) -> Observation:
        meta = info.get("observation_metadata", {}).get("text", {}).get("obs_nodes_info", {}) or {}
        ax_tree_text = obs.get("text", "") or ""
        ax_tree_text = _strip_invalid_warning(ax_tree_text)
        # If ScriptEnv returned the transient Magento warning, retry once after a short delay.
        sentinel = ax_tree_text.lower()
        if self.env and (
            "this tab contains invalid data" in sentinel
            or "the information in this tab has been changed" in sentinel
        ):
            try:
                time.sleep(0.5)
                obs_retry = self.env._get_obs()
                info_retry = {
                    "observation_metadata": self.env._get_obs_metadata(),
                    "page_url": info.get("page_url"),
                    "page": info.get("page", {}),
                    "storage_state": info.get("storage_state"),
                }
                ax_tree_text_retry = obs_retry.get("text", "") or ""
                ax_tree_text_retry = _strip_invalid_warning(ax_tree_text_retry)
                if ax_tree_text_retry and ax_tree_text_retry != ax_tree_text:
                    obs = obs_retry
                    info = info_retry
                    ax_tree_text = ax_tree_text_retry
            except Exception:
                pass

        ax_nodes = _parse_ax_nodes_from_text(ax_tree_text) or _parse_ax_nodes_from_meta(meta)
        if not self.include_url_in_axtree:
            ax_tree_text = strip_url_from_ax_tree(ax_tree_text)
        page = getattr(self.env, "page", None)
        html = ""
        if page:
            try:
                html = page.content()
            except Exception:
                html = ""
        url = ""
        if page:
            try:
                url = page.url
            except Exception:
                url = ""
        url = url or info.get("page", {}).get("url", "") or info.get("page_url") or self._last_url or ""
        self._last_url = url
        return Observation.build(
            url=url,
            html=html,
            ax_nodes=ax_nodes,
            ax_tree_text=ax_tree_text,
            extra_props=meta,
            storage_state=info.get("storage_state"),
        )

    def reset(self, start_url: str) -> Observation:
        if self.env:
            self.close()
        self.env, obs, info = self._build_env(start_url)
        return self._capture_observation(obs, info)

    def restore(self, url: str, storage_state: Optional[Any] = None) -> Observation:
        if storage_state is not None:
            self.storage_state = storage_state
        return self.reset(url)

    def act(self, interaction, text_value: Optional[str] = None) -> Observation:
        if not self.env:
            raise RuntimeError("Environment not initialized; call reset() first.")
        _, create_goto_url_action, create_id_based_action = self._lazy_imports()

        action_obj = None
        text_value = text_value or getattr(interaction, "text_hint", "") or ""

        if getattr(interaction, "target_url", None):
            action_obj = create_goto_url_action(interaction.target_url)
        elif getattr(interaction, "action_type", "") == "click" and getattr(interaction, "ax_id", None):
            action_str = f"click [{interaction.ax_id}]"
            action_obj = create_id_based_action(action_str)
        elif getattr(interaction, "action_type", "") == "type" and getattr(interaction, "ax_id", None):
            # Skip empty text to avoid ActionParsingError on malformed command.
            if text_value.strip():
                action_str = f"type [{interaction.ax_id}] [{text_value}] [0]"
                action_obj = create_id_based_action(action_str)
            else:
                logger.info("Skipping type action because text_value is empty (ax_id=%s)", interaction.ax_id)

        if action_obj is not None:
            obs, _, _, _, info = self.env.step(action_obj)
        else:
            page = getattr(self.env, "page", None)
            if not page:
                raise RuntimeError("ScriptBrowserEnv page not available for fallback actions.")
            try:
                if getattr(interaction, "action_type", "") == "click":
                    page.click(interaction.selector, timeout=self.timeout_ms)
                elif getattr(interaction, "action_type", "") == "type":
                    page.fill(interaction.selector, text_value, timeout=self.timeout_ms)
            except Exception as exc:  # pragma: no cover
                logger.warning("Fallback action failed: %s", exc)
            time.sleep(self.sleep_after_action)
            obs = self.env._get_obs()
            info = {"observation_metadata": self.env._get_obs_metadata(), "page_url": getattr(page, "url", None)}

        return self._capture_observation(obs, info)

    def close(self):
        if self.env:
            try:
                self.env.close()
            except Exception as exc:  # pragma: no cover
                # ScriptBrowserEnv sometimes complains about thread affinity on close; suppress noisy warning.
                logger.debug("ScriptBrowserEnv close skipped: %s", exc)
        self.env = None
        if self._config_file and self._config_file.exists():
            try:
                self._config_file.unlink()
            except Exception:
                pass
        self._config_file = None
