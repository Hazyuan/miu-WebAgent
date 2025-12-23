from __future__ import annotations

import json
import logging
import re
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..core import canonicalize_url
from ..core.models import ActionSpec
from ..extractors import Interaction
from ..llm.client import LLMClient
from ..prompts.builders import AXTreeSelectionPromptBuilder

logger = logging.getLogger(__name__)


_AX_NODE_PATTERN = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+'([^']*)'")
_URL_PATTERN = re.compile(r"url:\\s*(\\S+)")

_CLICK_ROLES = {"link", "button", "menuitem", "tab", "checkbox", "radio"}
_TYPE_ROLES = {"textbox", "combobox", "searchbox", "spinbutton"}


def _parse_ax_nodes_from_text(ax_tree_text: str) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for line in (ax_tree_text or "").splitlines():
        lower = line.lower()
        if "this tab contains invalid data" in lower or "the information in this tab has been changed" in lower:
            continue
        m = _AX_NODE_PATTERN.match(line.strip())
        if not m:
            continue
        node_id, role, name = m.group(1), m.group(2), m.group(3)
        nodes.append({"id": node_id, "role": role, "name": name, "text": line})
    return nodes


def _is_uninteractive_category(name: str) -> bool:
    lowered = (name or "").strip().lower()
    return "uninteractive" in lowered or "noninteractive" in lowered or "un-interactive" in lowered


@dataclass
class AXTreeSelectionPolicy:
    """
    AXTree-first selection policy.
    The LLM chooses actions by AXTree element ids (no DOM fallback).
    """

    model: str = "gpt-4o-mini"
    per_page: int = 6
    max_per_category: int = 2
    temperature: float = 0.2
    openai_client: Optional[LLMClient] = None
    prompt_builder: Optional[AXTreeSelectionPromptBuilder] = None
    call_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    last_prompt_messages: Optional[List[Dict[str, Any]]] = None
    last_raw_response: Optional[str] = None

    def rank(
        self,
        page_summary: str,
        interactions: List[Interaction],
        page_url: Optional[str] = None,
        selection_context: Optional[Dict[str, Any]] = None,
    ) -> List[Interaction]:
        if not interactions and not selection_context:
            return []

        phase = ""
        if selection_context and isinstance(selection_context, dict):
            phase = selection_context.get("phase") or ""

        ax_nodes = []
        axtree_text = ""
        visit_counts = {}
        if selection_context and isinstance(selection_context, dict):
            ax_nodes = selection_context.get("ax_nodes") or []
            axtree_text = selection_context.get("axtree_text") or ""
            visit_counts = selection_context.get("visit_counts") or {}

        if not ax_nodes and axtree_text:
            ax_nodes = _parse_ax_nodes_from_text(axtree_text)

        elements = self._build_elements(
            ax_nodes,
            page_url or page_summary,
            phase=phase,
            visit_counts=visit_counts,
        )
        phase_base = (phase or "").lower().startswith("base")
        if phase_base and not elements:
            return []
        prompt_messages = self._build_messages(page_url or page_summary, elements, selection_context, phase)

        try:
            logger.info(
                "AXTreeSelectionPolicy invoking model=%s with %d elements (per_page=%d, max_per_category=%d)",
                self.model,
                len(elements),
                self.per_page,
                self.max_per_category,
            )
            raw = self._call_model(prompt_messages)
            self.last_prompt_messages = prompt_messages
            self.last_raw_response = raw
            selected = self._parse_actions(raw, elements)
        except Exception as exc:  # pragma: no cover
            logger.warning("AXTreeSelectionPolicy failed to use LLM response, fallback to heuristic: %s", exc)
            selected = []

        ranked = self._actions_to_interactions(selected, elements, page_url or page_summary, selection_context)

        if ranked:
            return ranked[: self.per_page]
        if phase_base:
            return []
        # fallback: return existing interactions list if LLM output unusable
        return interactions[: self.per_page]

    def _build_elements(
        self,
        ax_nodes: List[Dict[str, Any]],
        page_url: str,
        phase: str,
        visit_counts: Dict[str, int],
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        elements: List[Dict[str, Any]] = []
        phase_base = (phase or "").lower().startswith("base")
        current = canonicalize_url(page_url)
        seen_ids = set()
        seen_urls = set()
        for node in ax_nodes:
            node_id = node.get("id") or node.get("nid")
            if node_id is None:
                continue
            node_id = str(node_id)
            if node_id in seen_ids:
                continue
            role = str(node.get("role") or "").strip().lower()
            if role not in (_CLICK_ROLES | _TYPE_ROLES):
                continue
            text = str(node.get("text") or "")
            url = None
            if text:
                match = _URL_PATTERN.search(text)
                if match:
                    url = match.group(1).strip()
            if phase_base:
                if not url:
                    continue
                canon = canonicalize_url(url)
                scheme = urlparse(url).scheme.lower()
                if scheme and scheme not in {"http", "https"}:
                    continue
                if canon == current:
                    continue
                if canon in seen_urls:
                    continue
                if visit_counts.get(canon, 0) > 0:
                    continue
            elements.append(
                {
                    "id": node_id,
                    "role": role,
                    "name": str(node.get("name") or ""),
                    "text": text,
                    "url": url or "",
                }
            )
            seen_ids.add(node_id)
            if phase_base and url:
                seen_urls.add(canonicalize_url(url))
            if len(elements) >= limit:
                break
        return elements

    def _build_messages(
        self,
        page_url: str,
        elements: List[Dict[str, Any]],
        selection_context: Optional[Dict[str, Any]],
        phase: str,
    ) -> list:
        builder = self.prompt_builder or AXTreeSelectionPromptBuilder()
        ctx = selection_context or {}
        filtered_ctx = {
            "visit_counts": ctx.get("visit_counts") or {},
        }
        return builder.build_messages(
            page_url=page_url,
            elements=elements,
            per_page=self.per_page,
            max_per_category=self.max_per_category,
            selection_context=filtered_ctx,
            phase=phase,
        )

    def _call_model(self, messages: list) -> str:
        client = self.openai_client or LLMClient(model=self.model, temperature=self.temperature)
        resp_text = client.chat(messages=messages, response_format={"type": "json_object"})
        self.call_count = client.token_usage.call_count
        self.total_prompt_tokens = client.token_usage.prompt_tokens
        self.total_completion_tokens = client.token_usage.completion_tokens
        logger.info(
            "AXTreeSelectionPolicy usage: calls=%d prompt_tokens=%d completion_tokens=%d",
            self.call_count,
            self.total_prompt_tokens,
            self.total_completion_tokens,
        )
        return resp_text

    def _parse_actions(self, raw: str, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            data = json.loads(raw)
        except Exception:
            return []

        element_ids = [e.get("id") for e in elements]

        def by_index(idx: int) -> Optional[str]:
            if 0 <= idx < len(element_ids):
                return element_ids[idx]
            return None

        actions: List[Tuple[str, Dict[str, Any]]] = []

        selection = data.get("selection")
        if isinstance(selection, list):
            for item in selection:
                if not isinstance(item, dict):
                    continue
                category = item.get("category") or "default"
                raw_actions = item.get("actions") or item.get("items") or item.get("indexes") or []
                if isinstance(raw_actions, list) and raw_actions and isinstance(raw_actions[0], int):
                    raw_actions = [{"action": "click", "element_id": by_index(idx)} for idx in raw_actions]
                if not isinstance(raw_actions, list):
                    continue
                for act in raw_actions:
                    actions.append((category, act))

        categorization = data.get("Categorization")
        if isinstance(categorization, dict):
            for category, raw_actions in categorization.items():
                if _is_uninteractive_category(category):
                    continue
                if isinstance(raw_actions, list) and raw_actions and isinstance(raw_actions[0], int):
                    raw_actions = [{"action": "click", "element_id": by_index(idx)} for idx in raw_actions]
                if not isinstance(raw_actions, list):
                    continue
                for act in raw_actions:
                    actions.append((category, act))

        if not actions and isinstance(data.get("actions"), list):
            for act in data.get("actions") or []:
                actions.append(("default", act))

        # enforce per-category cap and preserve order
        capped: List[Dict[str, Any]] = []
        cat_counts: Dict[str, int] = {}
        for category, act in actions:
            if _is_uninteractive_category(category):
                continue
            if cat_counts.get(category, 0) >= self.max_per_category:
                continue
            if not isinstance(act, dict):
                continue
            act = dict(act)
            act["category"] = category
            capped.append(act)
            cat_counts[category] = cat_counts.get(category, 0) + 1
            if len(capped) >= self.per_page * 2:
                break
        return capped

    def _actions_to_interactions(
        self,
        actions: List[Dict[str, Any]],
        elements: List[Dict[str, Any]],
        page_url: str,
        selection_context: Optional[Dict[str, Any]],
    ) -> List[Interaction]:
        id_map = {str(e.get("id")): e for e in elements if e.get("id") is not None}
        unclickable = set()
        explored = set()
        if selection_context:
            unclickable = set(selection_context.get("unclickable_hashes") or [])
            explored = set(selection_context.get("explored_hashes") or [])

        ranked: List[Interaction] = []
        seen = set()
        for act in actions:
            raw_action = (act.get("action") or act.get("type") or "").strip().lower()
            if raw_action not in {"click", "type"}:
                continue
            element_id = act.get("element_id") or act.get("ax_id") or act.get("id")
            if element_id is None:
                continue
            element_id = str(element_id)
            if element_id not in id_map:
                continue
            key = (raw_action, element_id)
            if key in seen:
                continue
            node = id_map[element_id]
            name = node.get("name") or ""
            role = node.get("role") or ""
            text = node.get("text") or ""
            desc = (f"{role} {name}".strip() or name or text or f"ax-{element_id}").strip()
            value = act.get("value") or ""
            text_hint = value if raw_action == "type" and value else (name if raw_action == "type" else None)
            if raw_action == "type" and not text_hint:
                continue
            inter = Interaction(
                action_type=raw_action,
                selector="",
                description=desc,
                target_url=None,
                text_hint=text_hint,
                ax_id=element_id,
                score=1.0,
            )
            spec = ActionSpec.from_interaction(inter)
            h = (page_url or "", spec.to_edge_label())
            if h in unclickable or h in explored:
                continue
            ranked.append(inter)
            seen.add(key)
            if len(ranked) >= self.per_page:
                break

        return ranked
