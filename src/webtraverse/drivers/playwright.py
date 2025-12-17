from __future__ import annotations

import logging
import time
from typing import Any, Optional

from playwright.sync_api import sync_playwright

from ..core import Observation, format_ax_tree

logger = logging.getLogger(__name__)


class PlaywrightDriver:
    """
    Minimal Playwright-based driver (no BrowserGym wrapper).
    """

    def __init__(
        self,
        headless: bool = True,
        storage_state: Optional[str] = None,
        timeout_ms: int = 30000,
        nav_retries: int = 3,
    ):
        self.headless = headless
        self.storage_state = storage_state
        self.timeout_ms = timeout_ms
        self.nav_retries = nav_retries
        self._pw = None
        self._browser = None
        self._context = None
        self._page = None

    def _ensure_started(self):
        if self._pw is None:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=self.headless)
            ctx_kwargs = {"storage_state": self.storage_state} if self.storage_state else {}
            self._context = self._browser.new_context(**ctx_kwargs)
            self._context.set_default_timeout(self.timeout_ms)
            self._page = self._context.new_page()

    def reset(self, start_url: str) -> Observation:
        self._ensure_started()
        self._navigate(start_url)
        ax_nodes, ax_text = self._ax_snapshot()
        return Observation.build(
            url=self._page.url,
            html=self._page.content(),
            ax_nodes=ax_nodes,
            ax_tree_text=ax_text,
            storage_state=None,
        )

    def restore(self, url: str, storage_state: Optional[Any] = None) -> Observation:
        self._ensure_started()
        self._navigate(url)
        ax_nodes, ax_text = self._ax_snapshot()
        return Observation.build(
            url=self._page.url,
            html=self._page.content(),
            ax_nodes=ax_nodes,
            ax_tree_text=ax_text,
            storage_state=None,
        )

    def act(self, interaction, text_value: Optional[str] = None) -> Observation:
        self._ensure_started()
        try:
            # Prefer explicit navigation when a target_url is known to avoid JS handlers that redirect back.
            if getattr(interaction, "target_url", None):
                logger.info("Navigating directly to %s", interaction.target_url)
                self._navigate(interaction.target_url)
            elif interaction.action_type == "click":
                logger.info("Clicking %s", interaction.selector)
                self._page.click(interaction.selector, timeout=self.timeout_ms)
            elif interaction.action_type == "type":
                logger.info("Typing into %s", interaction.selector)
                self._page.fill(interaction.selector, text_value or interaction.text_hint or "", timeout=self.timeout_ms)
            else:
                logger.warning("Unknown action_type %s, skipping", interaction.action_type)
        except Exception as exc:
            logger.warning("Playwright action failed (%s): %s", getattr(interaction, "description", ""), exc)
        ax_nodes, ax_text = self._ax_snapshot()
        return Observation.build(
            url=self._page.url,
            html=self._page.content(),
            ax_nodes=ax_nodes,
            ax_tree_text=ax_text,
            storage_state=None,
        )

    def close(self):
        try:
            if self._browser:
                self._browser.close()
        finally:
            if self._pw:
                self._pw.stop()
            self._browser = None
            self._context = None
            self._page = None
            self._pw = None

    def _navigate(self, url: str) -> None:
        """
        Navigate with retries and extended timeout to handle slow pages / flakiness.
        """
        last_err = None
        for attempt in range(1, self.nav_retries + 1):
            try:
                self._page.goto(url, wait_until="load", timeout=self.timeout_ms * 2)
                return
            except Exception as exc:
                last_err = exc
                logger.warning("Navigation attempt %d/%d to %s failed: %s", attempt, self.nav_retries, url, exc)
                time.sleep(1.0)
        if last_err:
            raise last_err

    def _ax_snapshot(self) -> tuple[Optional[list], Optional[str]]:
        """
        Capture a lightweight AXTree similar to SynthAgent: assign deterministic ids,
        keep role/name, and render a text tree for LLM input.
        """
        try:
            snap = self._page.accessibility.snapshot(root=None, interesting_only=True)
            flat = []

            def _walk(node, idx_iter):
                nid = next(idx_iter)
                flat.append({"id": nid, "name": node.get("name"), "role": node.get("role")})
                for child in node.get("children", []) or []:
                    _walk(child, idx_iter)

            _walk(snap or {}, iter(range(1_000_000)))
            text = format_ax_tree(flat)
            return flat, text
        except Exception as exc:  # pragma: no cover - best effort
            logger.debug("accessibility snapshot failed: %s", exc)
            return None, None
