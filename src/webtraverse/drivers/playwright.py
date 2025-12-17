from __future__ import annotations

import logging
import time
from typing import Any, Optional

from playwright.sync_api import sync_playwright

from ..core import Observation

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
        self._cdp = None

    def _ensure_started(self):
        if self._pw is None:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=self.headless)
            ctx_kwargs = {"storage_state": self.storage_state} if self.storage_state else {}
            self._context = self._browser.new_context(**ctx_kwargs)
            self._context.set_default_timeout(self.timeout_ms)
            self._page = self._context.new_page()
            try:
                self._cdp = self._context.new_cdp_session(self._page)
                self._cdp.send("Accessibility.enable")
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug("Failed to init CDP session: %s", exc)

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
            self._cdp = None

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
        Capture a CDP accessibility tree with bounds. Falls back to playwright snapshot.
        """
        try:
            client = self._cdp or self._context.new_cdp_session(self._page)
            try:
                client.send("Accessibility.enable")
            except Exception:
                pass
            tree_resp = client.send("Accessibility.getFullAXTree", {})
            nodes_raw = tree_resp.get("nodes", [])
            if not nodes_raw:
                raise ValueError("AXTree empty")

            node_map = {str(n.get("nodeId")): n for n in nodes_raw}

            def _bound_for_backend(backend_node_id: Any) -> Optional[list]:
                try:
                    resp = client.send("DOM.resolveNode", {"backendNodeId": int(backend_node_id)})
                    object_id = resp["object"]["objectId"]
                    rect_resp = client.send(
                        "Runtime.callFunctionOn",
                        {
                            "objectId": object_id,
                            "functionDeclaration": """
                                function() {
                                    if (this.nodeType == 3) {
                                        var range = document.createRange();
                                        range.selectNode(this);
                                        var rect = range.getBoundingClientRect().toJSON();
                                        range.detach();
                                        return rect;
                                    } else {
                                        return this.getBoundingClientRect().toJSON();
                                    }
                                }
                            """,
                            "returnByValue": True,
                        },
                    )
                    val = rect_resp["result"]["value"]
                    return [val.get("x", 0), val.get("y", 0), val.get("width", 0), val.get("height", 0)]
                except Exception:
                    return None

            ax_nodes = []

            def _dfs(nid: str, depth: int, lines: list[str]) -> None:
                node = node_map.get(nid, {})
                role = (node.get("role") or {}).get("value")
                name = (node.get("name") or {}).get("value", "")
                backend = node.get("backendDOMNodeId")
                union_bound = _bound_for_backend(backend) if backend else None
                ax_nodes.append(
                    {
                        "id": nid,
                        "role": role,
                        "name": name,
                        "backend_id": backend,
                        "union_bound": union_bound,
                    }
                )
                label = f"[{nid}] {role} '{name}'".strip()
                if union_bound:
                    label += f" bbox={union_bound}"
                lines.append("\t" * depth + label)
                for child in node.get("childIds", []) or []:
                    _dfs(str(child), depth + 1, lines)

            lines: list[str] = []
            root_id = str(nodes_raw[0].get("nodeId"))
            _dfs(root_id, 0, lines)

            # prepend tab titles for parity with SynthAgent
            try:
                pages = self._context.pages
                titles = [p.title() for p in pages]
                active_idx = pages.index(self._page)
                for i, t in enumerate(titles):
                    prefix = "Tab %d (current): " % i if i == active_idx else f"Tab {i}: "
                    titles[i] = prefix + t
                header = " | ".join(titles)
            except Exception:
                header = ""
            text = ("\n\n".join([header, "\n".join(lines)])).strip() if header else "\n".join(lines)
            return ax_nodes, text
        except Exception as exc:  # pragma: no cover - best effort
            logger.debug("accessibility snapshot via CDP failed: %s", exc)
            try:
                snap = self._page.accessibility.snapshot(root=None, interesting_only=True)
                flat = []

                def _walk(node, idx_iter):
                    nid = next(idx_iter)
                    flat.append({"id": nid, "name": node.get("name"), "role": node.get("role")})
                    for child in node.get("children", []) or []:
                        _walk(child, idx_iter)

                _walk(snap or {}, iter(range(1_000_000)))
                text = "\n".join(f"[{n.get('id')}] {n.get('role')} '{n.get('name') or ''}'" for n in flat)
                return flat, text
            except Exception as inner_exc:
                logger.debug("playwright accessibility snapshot failed: %s", inner_exc)
                return None, None
