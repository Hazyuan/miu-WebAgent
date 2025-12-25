from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from ..extractors import Interaction
from ..core.models import ActionSpec
from ..prompts.builders import CategorySelectionPromptBuilder
from ..llm.client import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class CategoryLLMPolicy:
    """
    LLM 驱动的分类采样策略：
    - 先让模型按语义类别分组，再对每类限量采样，提升探索多样性。
    - 通过 OpenAI Chat Completions 调用，可注入 mock client 方便单测。
    """

    model: str = "gpt-4o-mini"
    per_page: int = 6
    max_per_category: int = 2
    temperature: float = 0.2
    openai_client: Optional[LLMClient] = None  # 可注入自定义 client
    prompt_builder: Optional[CategorySelectionPromptBuilder] = None
    input_mode: str = "axtree+actions"
    last_categories: Dict[int, str] = None  # idx -> category
    call_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    _client: Optional[LLMClient] = None

    def rank(
        self,
        page_summary: str,
        interactions: List[Interaction],
        page_url: Optional[str] = None,
        selection_context: Optional[Dict[str, Any]] = None,
    ) -> List[Interaction]:
        if not interactions:
            return []

        phase = ""
        if selection_context and isinstance(selection_context, dict):
            phase = selection_context.get("phase") or ""

        axtree_text = ""
        if selection_context and isinstance(selection_context, dict):
            axtree_text = selection_context.get("axtree_text") or ""
        prompt_messages = self._build_messages(
            interactions,
            phase=phase,
            axtree_text=axtree_text,
            input_mode=self.input_mode,
        )
        try:
            logger.info(
                "CategoryLLMPolicy invoking model=%s with %d interactions (per_page=%d, max_per_category=%d)",
                self.model,
                len(interactions),
                self.per_page,
                self.max_per_category,
            )
            raw = self._call_model(prompt_messages)
            order_with_cat = self._parse_selection(raw, interactions)
            order = [idx for idx, _ in order_with_cat]
            self.last_categories = {idx: cat for idx, cat in order_with_cat}
            logger.info("CategoryLLMPolicy parsed %d selections from LLM response", len(order))
        except Exception as exc:  # pragma: no cover - 网络/依赖等异常时回退
            logger.warning("CategoryLLMPolicy failed to use LLM response, fallback to heuristic: %s", exc)
            self.last_categories = {}
            return interactions[: self.per_page]

        ranked = self._apply_order_with_weights(
            order_with_cat=order_with_cat,
            interactions=interactions,
            page_url=page_url,
            selection_context=selection_context,
        )

        return ranked or interactions[: self.per_page]

    def _call_model(self, messages: list) -> str:
        """
        调用 OpenAI Chat Completions，返回 content 文本。
        """
        if self.openai_client is not None:
            client = self.openai_client
        else:
            if self._client is None:
                self._client = LLMClient(model=self.model, temperature=self.temperature)
            client = self._client
        resp_text = client.chat(messages=messages, response_format={"type": "json_object"}, caller=self.__class__.__name__)
        self.call_count = client.token_usage.call_count
        self.total_prompt_tokens = client.token_usage.prompt_tokens
        self.total_completion_tokens = client.token_usage.completion_tokens
        logger.info(
            "CategoryLLMPolicy usage: calls=%d prompt_tokens=%d completion_tokens=%d",
            self.call_count,
            self.total_prompt_tokens,
            self.total_completion_tokens,
        )
        return resp_text

    def _build_messages(
        self,
        interactions: List[Interaction],
        phase: str = "",
        axtree_text: str = "",
        input_mode: str = "axtree+actions",
    ) -> list:
        builder = self.prompt_builder or CategorySelectionPromptBuilder()
        payload = [
            {
                "action_type": inter.action_type,
                "description": inter.description,
                "selector": inter.selector,
                "target_url": inter.target_url,
                "ax_id": inter.ax_id,
            }
            for inter in interactions
        ]
        return builder.build_messages(
            payload,
            self.per_page,
            self.max_per_category,
            phase=phase,
            axtree_text=axtree_text,
            input_mode=input_mode,
        )

    def _parse_selection(self, raw: str, interactions: List[Interaction]) -> List[Tuple[int, str]]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

        selection = data.get("selection", [])
        order: List[Tuple[int, str]] = []
        seen = set()
        category_counts = {}
        id_to_idx: Dict[str, int] = {}
        for idx, inter in enumerate(interactions):
            if inter.ax_id is not None and str(inter.ax_id) not in id_to_idx:
                id_to_idx[str(inter.ax_id)] = idx
        for item in selection:
            if not isinstance(item, dict):
                continue
            category = item.get("category", "_")
            elements = item.get("elements") or item.get("actions") or []
            for elem in elements:
                if category_counts.get(category, 0) >= self.max_per_category:
                    break
                elem_id = None
                if isinstance(elem, dict):
                    elem_id = elem.get("element_id") or elem.get("ax_id") or elem.get("id")
                else:
                    elem_id = elem
                if elem_id is None:
                    continue
                idx = id_to_idx.get(str(elem_id))
                if idx is None or idx in seen:
                    continue
                order.append((idx, category))
                seen.add(idx)
                category_counts[category] = category_counts.get(category, 0) + 1
            idxs = item.get("indexes", []) or []
            for idx in idxs:
                if category_counts.get(category, 0) >= self.max_per_category:
                    break
                if isinstance(idx, int) and 0 <= idx < len(interactions) and idx not in seen:
                    order.append((idx, category))
                    seen.add(idx)
                    category_counts[category] = category_counts.get(category, 0) + 1
        return order

    def _apply_order_with_weights(
        self,
        order_with_cat: List[Tuple[int, str]],
        interactions: List[Interaction],
        page_url: Optional[str],
        selection_context: Optional[Dict[str, Any]],
    ) -> List[Interaction]:
        """
        Combine LLM order with simple weighting:
        - skip unclickable hashes if provided
        - prefer unexplored actions
        - lightly downweight high-visit targets
        """
        if not order_with_cat:
            return []

        unclickable: Set[Tuple[str, str]] = set()
        explored: Set[Tuple[str, str]] = set()
        visit_counts: Dict[str, int] = {}
        if selection_context:
            unclickable = set(selection_context.get("unclickable_hashes") or [])
            explored = set(selection_context.get("explored_hashes") or [])
            visit_counts = dict(selection_context.get("visit_counts") or {})

        scored: List[Tuple[float, Interaction]] = []
        for rank_idx, (idx, category) in enumerate(order_with_cat):
            if not (0 <= idx < len(interactions)):
                continue
            inter = interactions[idx]
            spec = ActionSpec.from_interaction(inter)
            h = (page_url or "", spec.to_edge_label())
            if h in unclickable:
                continue
            score = max(1.0, (len(order_with_cat) - rank_idx))  # base from LLM rank
            if h not in explored:
                score += 2.0
            target_url = inter.target_url or ""
            visit = visit_counts.get(target_url, 0)
            score -= min(1.0, visit * 0.1)  # mild penalty for heavily visited urls
            scored.append((score, inter))
            if len(scored) >= self.per_page:
                break

        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [i for _, i in scored][: self.per_page]
        seen_ids = {id(i) for i in ranked}
        # backfill if LLM suggested too few after filtering
        if len(ranked) < self.per_page:
            for inter in interactions:
                if id(inter) in seen_ids:
                    continue
                spec = ActionSpec.from_interaction(inter)
                h = (page_url or "", spec.to_edge_label())
                if h in unclickable:
                    continue
                ranked.append(inter)
                seen_ids.add(id(inter))
                if len(ranked) >= self.per_page:
                    break
        return ranked
