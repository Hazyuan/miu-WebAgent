from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from ..core import Observation, normalize_text
from ..core.accessibility import normalize_axtree_for_hash, strip_url_from_ax_tree

logger = logging.getLogger(__name__)


def _parse_ax_nodes_from_text(ax_tree_text: str) -> list[dict[str, Any]]:
    """Parse nodes directly from ax_tree_text lines to keep ids aligned with the tree text."""
    nodes = []
    pattern = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+(?:'([^']*)'|\"([^\"]*)\")")
    for line in (ax_tree_text or "").splitlines():
        lower = line.lower()
        if "this tab contains invalid data" in lower or "the information in this tab has been changed" in lower:
            continue
        m = pattern.match(line.strip())
        if not m:
            continue
        node_id, role = m.group(1), m.group(2)
        name = m.group(3) if m.group(3) is not None else (m.group(4) or "")
        nodes.append({"id": node_id, "role": role, "name": name, "text": line})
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


def _resolve_ax_id(ax_nodes: list[dict[str, Any]], desc: str, preferred: Optional[str]) -> Optional[str]:
    desc_norm = normalize_text(desc).lower()
    if preferred:
        for node in ax_nodes:
            if str(node.get("id")) == str(preferred):
                if not desc_norm:
                    return str(preferred)
                name = normalize_text(node.get("name") or "").lower()
                if name and (name == desc_norm or name in desc_norm or desc_norm in name):
                    return str(preferred)
                break
    if desc_norm:
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            if name and name == desc_norm:
                return str(node.get("id"))
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            if name and (name in desc_norm or desc_norm in name):
                return str(node.get("id"))
    return str(preferred) if preferred else None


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
        post_action_poll_ms: int = 400,
        post_action_max_polls: int = 3,
    ):
        self.headless = headless
        self.storage_state = storage_state
        self.viewport_size = viewport_size or {"width": 1280, "height": 720}
        self.sleep_after_action = sleep_after_action
        self.timeout_ms = timeout_ms
        self.nav_retries = nav_retries
        self.include_url_in_axtree = include_url_in_axtree
        self.post_action_poll_ms = post_action_poll_ms
        self.post_action_max_polls = post_action_max_polls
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
        # Retry once if ScriptEnv returns invalid/busy/near-empty AXTree text.
        if self.env:
            try:
                for _ in range(2):
                    ax_nodes_probe = _parse_ax_nodes_from_text(ax_tree_text)
                    sentinel = ax_tree_text.lower()
                    needs_retry = (
                        "this tab contains invalid data" in sentinel
                        or "the information in this tab has been changed" in sentinel
                        or "busy:" in sentinel
                        or len(ax_nodes_probe) <= 1
                    )
                    if not needs_retry:
                        break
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
                    if ax_tree_text_retry:
                        obs = obs_retry
                        info = info_retry
                        ax_tree_text = ax_tree_text_retry
            except Exception:
                pass

        ax_nodes = _parse_ax_nodes_from_text(ax_tree_text)
        if not ax_nodes:
            logger.warning("AXTree text parse produced no nodes; ax_nodes left empty to avoid mixed sources.")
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

    def _poll_after_action(self, base_obs: Observation, info: dict) -> Observation:
        if not self.env or self.post_action_max_polls <= 0:
            return base_obs
        base_norm = normalize_axtree_for_hash(base_obs.ax_tree_text or "")
        last_obs = base_obs
        for _ in range(self.post_action_max_polls):
            time.sleep(max(self.post_action_poll_ms, 0) / 1000.0)
            obs_retry = self.env._get_obs()
            info_retry = {
                "observation_metadata": self.env._get_obs_metadata(),
                "page_url": info.get("page_url"),
                "page": info.get("page", {}),
                "storage_state": info.get("storage_state"),
            }
            candidate = self._capture_observation(obs_retry, info_retry)
            cand_norm = normalize_axtree_for_hash(candidate.ax_tree_text or "")
            last_obs = candidate
            if cand_norm and cand_norm != base_norm:
                return candidate
        return last_obs

    def reset(self, start_url: str) -> Observation:
        if self.env:
            self.close()
        self.env, obs, info = self._build_env(start_url)
        captured = self._capture_observation(obs, info)
        return self._poll_after_action(captured, info)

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
        action_type = getattr(interaction, "action_type", "") or ""
        ax_id = getattr(interaction, "ax_id", None)
        target_url = getattr(interaction, "target_url", None)

        if action_type in {"click", "type"} and (ax_id or getattr(interaction, "description", None)):
            try:
                obs_snapshot = self.env._get_obs()
                info_snapshot = {
                    "observation_metadata": self.env._get_obs_metadata(),
                    "page_url": getattr(getattr(self.env, "page", None), "url", None),
                }
                snap_obs = self._capture_observation(obs_snapshot, info_snapshot)
                snap_obs = self._poll_after_action(snap_obs, info_snapshot)
                ax_text = snap_obs.ax_tree_text or ""
                ax_nodes = _parse_ax_nodes_from_text(ax_text)
                resolved = _resolve_ax_id(ax_nodes, getattr(interaction, "description", "") or "", ax_id)
                if resolved:
                    ax_id = resolved
            except Exception:
                pass

        if action_type == "click" and ax_id:
            action_str = f"click [{ax_id}]"
            action_obj = create_id_based_action(action_str)
        elif action_type == "type" and ax_id:
            # Skip empty text to avoid ActionParsingError on malformed command.
            if text_value.strip():
                action_str = f"type [{ax_id}] [{text_value}] [0]"
                action_obj = create_id_based_action(action_str)
            else:
                logger.info("Skipping type action because text_value is empty (ax_id=%s)", interaction.ax_id)
        elif action_type in {"navigate", "goto"} and target_url:
            action_obj = create_goto_url_action(target_url)
        elif target_url and not ax_id:
            action_obj = create_goto_url_action(target_url)

        if action_obj is not None:
            obs, _, _, _, info = self.env.step(action_obj)
            captured = self._capture_observation(obs, info)
            return self._poll_after_action(captured, info)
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

        captured = self._capture_observation(obs, info)
        return self._poll_after_action(captured, info)

    def replay_actions(self, actions: list[str]) -> Observation:
        if not self.env:
            raise RuntimeError("Environment not initialized; call reset() first.")
        if not actions:
            obs = self.env._get_obs()
            info = {
                "observation_metadata": self.env._get_obs_metadata(),
                "page_url": getattr(getattr(self.env, "page", None), "url", None),
            }
            return self._capture_observation(obs, info)

        _, create_goto_url_action, create_id_based_action = self._lazy_imports()
        obs = None
        info = None
        last_obs: Optional[Observation] = None
        last_info: Optional[dict[str, Any]] = None
        for step in actions:
            action_obj = None
            if isinstance(step, dict):
                raw_type = (step.get("action_type") or "").lower()
                target_url = step.get("target_url")
                obs_snapshot = self.env._get_obs()
                ax_text = obs_snapshot.get("text", "") or ""
                ax_nodes = _parse_ax_nodes_from_text(ax_text)
                step_desc = step.get("description") or ""
                preferred_id = step.get("ax_id")
                ax_id = _resolve_ax_id(ax_nodes, step_desc, preferred_id)
                if raw_type in {"navigate", "goto"} and target_url:
                    action_obj = create_goto_url_action(target_url or "")
                elif ax_id:
                    if raw_type == "type":
                        text_value = step.get("text_hint") or ""
                        if not text_value.strip():
                            logger.info("Skipping replay type action because text_value is empty (ax_id=%s)", ax_id)
                            continue
                        action_str = f"type [{ax_id}] [{text_value}] [0]"
                        action_obj = create_id_based_action(action_str)
                    else:
                        action_str = f"click [{ax_id}]"
                        action_obj = create_id_based_action(action_str)
                elif target_url:
                    action_obj = create_goto_url_action(target_url or "")
                else:
                    logger.warning("Replay failed to resolve ax_id for step=%s", step_desc)
                    continue
            else:
                action_str = (step or "").strip()
                if not action_str:
                    continue
                if action_str.startswith("goto ["):
                    url = action_str[len("goto [") :].rstrip("]")
                    action_obj = create_goto_url_action(url)
                else:
                    action_obj = create_id_based_action(action_str)
            if action_obj is None:
                continue
            obs, _, _, _, info = self.env.step(action_obj)
            captured = self._capture_observation(obs, info)
            last_obs = self._poll_after_action(captured, info)
            last_info = info
        if last_obs is not None:
            return last_obs
        obs = self.env._get_obs()
        info = last_info or {
            "observation_metadata": self.env._get_obs_metadata(),
            "page_url": getattr(getattr(self.env, "page", None), "url", None),
        }
        captured = self._capture_observation(obs, info)
        return self._poll_after_action(captured, info)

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
