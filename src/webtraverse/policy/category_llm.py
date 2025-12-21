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
    last_categories: Dict[int, str] = None  # idx -> category
    call_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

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

        prompt_messages = self._build_messages(page_summary, interactions, phase=phase)
        try:
            logger.info(
                "CategoryLLMPolicy invoking model=%s with %d interactions (per_page=%d, max_per_category=%d)",
                self.model,
                len(interactions),
                self.per_page,
                self.max_per_category,
            )
            raw = self._call_model(prompt_messages)
            order_with_cat = self._parse_indexes(raw, len(interactions))
            order = [idx for idx, _ in order_with_cat]
            self.last_categories = {idx: cat for idx, cat in order_with_cat}
            logger.info("CategoryLLMPolicy parsed %d indexes from LLM response", len(order))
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
        client = self.openai_client or LLMClient(model=self.model, temperature=self.temperature)
        resp_text = client.chat(messages=messages, response_format={"type": "json_object"})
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

    def _build_messages(self, page_summary: str, interactions: List[Interaction], phase: str = "") -> list:
        builder = self.prompt_builder or CategorySelectionPromptBuilder()
        payload = [
            {
                "action_type": inter.action_type,
                "description": inter.description,
                "selector": inter.selector,
                "target_url": inter.target_url,
            }
            for inter in interactions
        ]
        return builder.build_messages(page_summary, payload, self.per_page, self.max_per_category, phase=phase)

    def _parse_indexes(self, raw: str, n: int) -> List[Tuple[int, str]]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

        selection = data.get("selection", [])
        order: List[Tuple[int, str]] = []
        seen = set()
        category_counts = {}
        for item in selection:
            if not isinstance(item, dict):
                continue
            category = item.get("category", "_")
            idxs = item.get("indexes", [])
            for idx in idxs:
                if category_counts.get(category, 0) >= self.max_per_category:
                    break
                if isinstance(idx, int) and 0 <= idx < n and idx not in seen:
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
            action_format = selection_context.get("action_format") or "browsergym"
        else:
            action_format = "browsergym"

        seen_signatures: Set[Tuple[str, str, str]] = set()
        scored: List[Tuple[float, Interaction]] = []
        for rank_idx, (idx, category) in enumerate(order_with_cat):
            if not (0 <= idx < len(interactions)):
                continue
            inter = interactions[idx]
            spec = ActionSpec.from_interaction(inter)
            h = (page_url or "", spec.to_edge_label(action_format))
            if h in unclickable:
                continue
            sig = (
                inter.action_type,
                (inter.description or "").strip().lower(),
                (inter.target_url or "").strip().lower(),
            )
            if sig in seen_signatures:
                continue
            score = max(1.0, (len(order_with_cat) - rank_idx))  # base from LLM rank
            if h not in explored:
                score += 2.0
            target_url = inter.target_url or ""
            visit = visit_counts.get(target_url, 0)
            score -= min(1.0, visit * 0.1)  # mild penalty for heavily visited urls
            scored.append((score, inter))
            seen_signatures.add(sig)
            if len(scored) >= self.per_page:
                break

        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [i for _, i in scored][: self.per_page]
        seen_ids = {id(i) for i in ranked}
        ranked_sigs: Set[Tuple[str, str, str]] = {
            (r.action_type, (r.description or "").strip().lower(), (r.target_url or "").strip().lower()) for r in ranked
        }
        # backfill if LLM suggested too few after filtering
        if len(ranked) < self.per_page:
            for inter in interactions:
                if id(inter) in seen_ids:
                    continue
                spec = ActionSpec.from_interaction(inter)
                h = (page_url or "", spec.to_edge_label(action_format))
                if h in unclickable:
                    continue
                sig = (
                    inter.action_type,
                    (inter.description or "").strip().lower(),
                    (inter.target_url or "").strip().lower(),
                )
                if sig in ranked_sigs:
                    continue
                ranked.append(inter)
                seen_ids.add(id(inter))
                ranked_sigs.add(sig)
                if len(ranked) >= self.per_page:
                    break
        return ranked
