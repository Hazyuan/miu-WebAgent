from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from ..core import Observation, normalize_text
from ..core.accessibility import strip_url_from_ax_tree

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
        current_viewport_only: bool = False,
        include_url_in_axtree: bool = False,
    ):
        self.headless = headless
        self.storage_state = storage_state
        self.viewport_size = viewport_size or {"width": 1280, "height": 720}
        self.sleep_after_action = sleep_after_action
        self.timeout_ms = timeout_ms
        self.nav_retries = nav_retries
        self.current_viewport_only = current_viewport_only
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
            current_viewport_only=self.current_viewport_only,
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

    def _wait_for_load(self) -> None:
        page = getattr(self.env, "page", None)
        if not page:
            return
        try:
            page.wait_for_load_state("domcontentloaded", timeout=self.timeout_ms)
        except Exception:
            pass

    def _refresh_observation(self) -> tuple[dict, dict]:
        if not self.env:
            return {}, {}
        obs = self.env._get_obs()
        page = getattr(self.env, "page", None)
        info = {
            "observation_metadata": self.env._get_obs_metadata(),
            "page_url": getattr(page, "url", None) if page else None,
        }
        return obs, info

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
        text_value = text_value or ""
        action_type = getattr(interaction, "action_type", "") or ""
        ax_id = getattr(interaction, "ax_id", None)
        target_url = getattr(interaction, "target_url", None)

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
            self._wait_for_load()
            obs, info = self._refresh_observation()
            return self._capture_observation(obs, info)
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

    def _resolve_replay_ax_id(self, preferred_id: Optional[str], desc: str, ax_tree_text: str) -> Optional[str]:
        if not ax_tree_text:
            return preferred_id
        nodes = _parse_ax_nodes_from_text(ax_tree_text)
        if preferred_id and any(str(n.get("id")) == str(preferred_id) for n in nodes):
            return str(preferred_id)
        norm_desc = normalize_text(desc or "").lower().strip()
        if norm_desc:
            for node in nodes:
                name = normalize_text(node.get("name") or "").lower().strip()
                if name == norm_desc:
                    return str(node.get("id"))
            for node in nodes:
                name = normalize_text(node.get("name") or "").lower().strip()
                if name and norm_desc in name:
                    return str(node.get("id"))
        return str(preferred_id) if preferred_id else None

    @staticmethod
    def _normalize_selector(selector: Optional[str], xpath: Optional[str]) -> str:
        if xpath:
            xpath = xpath.strip()
            if xpath and not xpath.startswith("xpath="):
                return f"xpath={xpath}"
            return xpath
        selector = (selector or "").strip()
        if selector.startswith("text="):
            return ""
        return selector

    def replay_actions(self, actions: list[str], trace: bool = False):
        if not self.env:
            raise RuntimeError("Environment not initialized; call reset() first.")
        if not actions:
            obs = self.env._get_obs()
            info = {
                "observation_metadata": self.env._get_obs_metadata(),
                "page_url": getattr(getattr(self.env, "page", None), "url", None),
            }
            captured = self._capture_observation(obs, info)
            return (captured, []) if trace else captured

        _, create_goto_url_action, create_id_based_action = self._lazy_imports()
        obs = None
        info = None
        last_obs: Optional[Observation] = None
        last_info: Optional[dict[str, Any]] = None
        step_logs: list[dict[str, Any]] = []
        for idx, step in enumerate(actions):
            action_obj = None
            before_obs, _ = self._refresh_observation()
            before_text = ""
            try:
                if isinstance(before_obs, dict):
                    before_text = _strip_invalid_warning(before_obs.get("text", "") or "")
            except Exception:
                before_text = ""
            before_url = getattr(getattr(self.env, "page", None), "url", None)
            raw_type = ""
            step_desc = ""
            preferred_id = None
            resolved_id = None
            fallback_selector = ""
            if isinstance(step, dict):
                raw_type = (step.get("action_type") or "").lower()
                target_url = step.get("target_url")
                step_desc = step.get("description") or ""
                preferred_id = step.get("ax_id")
                resolved_id = self._resolve_replay_ax_id(preferred_id, step_desc, before_text)
                if preferred_id and resolved_id and str(resolved_id) != str(preferred_id):
                    logger.info("Replay remapped ax_id %s -> %s (%s)", preferred_id, resolved_id, step_desc)
                fallback_selector = self._normalize_selector(step.get("selector"), step.get("xpath"))
                if raw_type in {"navigate", "goto"} and target_url:
                    action_obj = create_goto_url_action(target_url or "")
                elif resolved_id:
                    if raw_type == "type":
                        text_value = step.get("text_hint") or ""
                        if not text_value.strip():
                            logger.info("Skipping replay type action because text_value is empty (ax_id=%s)", preferred_id)
                            continue
                        action_str = f"type [{resolved_id}] [{text_value}] [0]"
                        action_obj = create_id_based_action(action_str)
                    else:
                        action_str = f"click [{resolved_id}]"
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
            self._wait_for_load()
            obs, info = self._refresh_observation()
            after_url = getattr(getattr(self.env, "page", None), "url", None)
            after_text = ""
            try:
                if isinstance(obs, dict):
                    after_text = _strip_invalid_warning(obs.get("text", "") or "")
            except Exception:
                after_text = ""
            changed_url = bool(before_url and after_url and before_url != after_url)
            changed_tree = bool(after_text and before_text and after_text != before_text)
            success = changed_url or changed_tree
            fallback_used = False
            if not success and fallback_selector and raw_type in {"click", "type"}:
                page = getattr(self.env, "page", None)
                if page:
                    try:
                        if raw_type == "type":
                            text_value = step.get("text_hint") or ""
                            if text_value.strip():
                                page.fill(fallback_selector, text_value, timeout=self.timeout_ms)
                            else:
                                raise RuntimeError("Empty text_value for selector fallback.")
                        else:
                            page.click(fallback_selector, timeout=self.timeout_ms)
                        self._wait_for_load()
                        obs, info = self._refresh_observation()
                        after_url = getattr(getattr(self.env, "page", None), "url", None)
                        after_text = ""
                        try:
                            if isinstance(obs, dict):
                                after_text = _strip_invalid_warning(obs.get("text", "") or "")
                        except Exception:
                            after_text = ""
                        changed_url = bool(before_url and after_url and before_url != after_url)
                        changed_tree = bool(after_text and before_text and after_text != before_text)
                        success = changed_url or changed_tree
                        fallback_used = True
                    except Exception as exc:
                        logger.warning("Replay selector fallback failed: %s", exc)
            step_logs.append(
                {
                    "index": idx,
                    "action_type": raw_type if isinstance(step, dict) else "raw",
                    "description": step_desc if isinstance(step, dict) else "",
                    "ax_id": preferred_id if isinstance(step, dict) else None,
                    "resolved_ax_id": resolved_id if isinstance(step, dict) else None,
                    "selector": fallback_selector or None,
                    "fallback_used": fallback_used,
                    "action": step,
                    "url_before": before_url,
                    "url_after": after_url,
                    "changed_url": changed_url,
                    "changed_tree": changed_tree,
                    "success": success,
                }
            )
            logger.info(
                "Replay step %d success=%s changed_url=%s changed_tree=%s url=%s",
                idx,
                success,
                changed_url,
                changed_tree,
                after_url or "",
            )
            captured = self._capture_observation(obs, info)
            last_obs = captured
            last_info = info
        if last_obs is not None:
            return (last_obs, step_logs) if trace else last_obs
        obs = self.env._get_obs()
        info = last_info or {
            "observation_metadata": self.env._get_obs_metadata(),
            "page_url": getattr(getattr(self.env, "page", None), "url", None),
        }
        captured = self._capture_observation(obs, info)
        return (captured, step_logs) if trace else captured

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
