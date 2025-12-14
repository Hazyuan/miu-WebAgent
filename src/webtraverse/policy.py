from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional

from .elements import Interaction


PolicyFn = Callable[[str, List[Interaction]], List[Interaction]]


@dataclass
class HeuristicPolicy:
    """
    Simple policy that keeps the top-N interactions by heuristic score.
    """

    per_page: int = 6

    def rank(self, page_summary: str, interactions: List[Interaction]) -> List[Interaction]:
        return interactions[: self.per_page]


@dataclass
class LLMPolicy:
    """
    LLM-driven policy that scores interactions using a provided model callable.

    The callable must accept a prompt string and return a list of integer indexes
    representing the preferred order, or a list of Interaction objects.
    """

    model_fn: Callable[[str], str]
    per_page: int = 6

    def rank(self, page_summary: str, interactions: List[Interaction]) -> List[Interaction]:
        prompt = self._build_prompt(page_summary, interactions)
        raw = self.model_fn(prompt)
        order = self._parse_ranking(raw, len(interactions))
        ranked = []
        for idx in order:
            if 0 <= idx < len(interactions):
                ranked.append(interactions[idx])
            if len(ranked) >= self.per_page:
                break
        # fallback to heuristic ordering if parsing failed
        return ranked or interactions[: self.per_page]

    def _build_prompt(self, page_summary: str, interactions: List[Interaction]) -> str:
        lines = [
            "You are ranking interactive elements for a web exploration agent.",
            "Return a list of indexes (0-based) in priority order for exploration.",
            f"Page summary: {page_summary or 'N/A'}",
            "Candidates:",
        ]
        for idx, inter in enumerate(interactions):
            lines.append(f"[{idx}] type={inter.action_type} text='{inter.description}' selector='{inter.selector}' target_url='{inter.target_url}'")
        lines.append("Respond with a comma-separated list of indexes, highest priority first.")
        return "\n".join(lines)

    def _parse_ranking(self, raw: str, n: int) -> List[int]:
        parts = str(raw).replace("[", "").replace("]", "").split(",")
        order: List[int] = []
        for part in parts:
            try:
                val = int(part.strip())
                if 0 <= val < n:
                    order.append(val)
            except ValueError:
                continue
        return order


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
    openai_client: Optional[Callable[..., Any]] = None  # 可注入自定义 client
    call_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def rank(self, page_summary: str, interactions: List[Interaction]) -> List[Interaction]:
        if not interactions:
            return []

        prompt = self._build_prompt(page_summary, interactions)
        try:
            logger.info(
                "CategoryLLMPolicy invoking model=%s with %d interactions (per_page=%d, max_per_category=%d)",
                self.model,
                len(interactions),
                self.per_page,
                self.max_per_category,
            )
            raw = self._call_model(prompt)
            order = self._parse_indexes(raw, len(interactions))
            logger.info("CategoryLLMPolicy parsed %d indexes from LLM response", len(order))
        except Exception as exc:  # pragma: no cover - 网络/依赖等异常时回退
            logger.warning("CategoryLLMPolicy failed to use LLM response, fallback to heuristic: %s", exc)
            return interactions[: self.per_page]

        ranked = []
        seen = set()
        for idx in order:
            if idx in seen:
                continue
            if 0 <= idx < len(interactions):
                ranked.append(interactions[idx])
                seen.add(idx)
            if len(ranked) >= self.per_page:
                break

        return ranked or interactions[: self.per_page]

    def _call_model(self, prompt: str) -> str:
        """
        调用 OpenAI Chat Completions，返回 content 文本。
        """
        client = self.openai_client
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - 缺依赖时提示
                raise RuntimeError("openai package is required for CategoryLLMPolicy") from exc
            client = OpenAI()

        logger.debug("CategoryLLMPolicy prompt:\n%s", prompt)

        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个网页探索代理的规划器，需要在保持多样性的前提下挑选有限的可交互元素。\n"
                        f"每个类别最多返回 {self.max_per_category} 个索引，总量不超过 {self.per_page}。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        self.call_count += 1
        usage = getattr(resp, "usage", None)
        if usage:
            # OpenAI SDK returns usage as an object or dict-like
            prompt_tokens = getattr(usage, "prompt_tokens", None) or getattr(usage, "prompt_tokens", 0)
            completion_tokens = getattr(usage, "completion_tokens", None) or getattr(usage, "completion_tokens", 0)
            if isinstance(usage, dict):
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens or 0)
                completion_tokens = usage.get("completion_tokens", completion_tokens or 0)
            self.total_prompt_tokens += int(prompt_tokens or 0)
            self.total_completion_tokens += int(completion_tokens or 0)
        logger.info(
            "CategoryLLMPolicy usage: calls=%d prompt_tokens=%d completion_tokens=%d",
            self.call_count,
            self.total_prompt_tokens,
            self.total_completion_tokens,
        )
        return resp.choices[0].message.content or ""

    def _build_prompt(self, page_summary: str, interactions: List[Interaction]) -> str:
        """
        让 LLM 输出 JSON：
        {
          "selection": [
            {"category": "导航/入口", "indexes": [0, 2]},
            {"category": "商品详情", "indexes": [3]}
          ]
        }
        约束：
        - 每类最多 max_per_category 个索引，总量不超过 per_page。
        - 优先选择能带来新页面/新功能的入口，避免重复“加入愿望单/加入购物车”等无导航动作。
        - 同质描述（大量商品）尽量只保留少数代表。
        """
        lines = []
        lines.append(f"当前页摘要: {page_summary or 'N/A'}")
        lines.append("候选交互列表 (index, type, text, selector, target_url):")
        for idx, inter in enumerate(interactions):
            lines.append(
                f"[{idx}] type={inter.action_type} text='{inter.description}' selector='{inter.selector}' target_url='{inter.target_url}'"
            )
        lines.append(
            "请输出 JSON，字段 selection=[{category: 字符串, indexes: [int, ...]}]；"
            f"每个 category 的 indexes 数量 <= {self.max_per_category}，总返回数 <= {self.per_page}。"
        )
        lines.append("优先保留：分类/导航入口、搜索/过滤、登录/账户、跳转到新页面的链接。")
        lines.append("降低优先级：重复的商品详情、无跳转的 CTA（如 Add to Wish List）。")
        lines.append("必须是有效 JSON，不要额外解释。")
        return "\n".join(lines)

    def _parse_indexes(self, raw: str, n: int) -> List[int]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

        selection = data.get("selection", [])
        order: List[int] = []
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
                    order.append(idx)
                    seen.add(idx)
                    category_counts[category] = category_counts.get(category, 0) + 1
        return order
logger = logging.getLogger(__name__)
