from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..llm.client import LLMClient
from ..prompts import PromptManager
from ..prompts.builders import ActionSelectionPromptBuilder


@dataclass
class ActionSelectorAgent:
    """
    LLM-based selector for choosing next actions from candidate interactions.
    """

    llm_client: LLMClient
    prompt_manager: Optional[PromptManager] = None
    prompt_builder: Optional[ActionSelectionPromptBuilder] = None
    last_prompt_messages: Optional[List[Dict[str, Any]]] = field(default=None, init=False)
    last_raw_response: Optional[str] = field(default=None, init=False)

    def _get_builder(self) -> ActionSelectionPromptBuilder:
        if self.prompt_builder:
            return self.prompt_builder
        if not self.prompt_manager:
            raise ValueError("PromptManager is required when prompt_builder is not provided.")
        return self.prompt_manager.get_builder("action_selection")

    def select_indexes(
        self,
        page_url: str,
        node_trace: List[str],
        interactions: List[Dict[str, Any]],
        selection_context: Optional[Dict[str, Any]],
        axtree_text: Optional[str],
        top_k: int,
        phase: Optional[str] = None,
    ) -> List[int]:
        builder = self._get_builder()
        messages = builder.build_messages(
            page_url=page_url,
            node_trace=node_trace,
            interactions=interactions,
            selection_context=selection_context or {},
            axtree_text=axtree_text,
            top_k=top_k,
            phase=phase,
        )
        self.last_prompt_messages = messages
        raw = self.llm_client.chat(messages=messages, response_format={"type": "json_object"})
        self.last_raw_response = raw
        return self._parse_indexes(raw, len(interactions))

    @staticmethod
    def _parse_indexes(raw: str, n: int) -> List[int]:
        try:
            data = json.loads(raw)
        except Exception:
            return []
        idxs = data.get("indexes", [])
        if not isinstance(idxs, list):
            return []
        order: List[int] = []
        seen = set()
        for idx in idxs:
            if isinstance(idx, int) and 0 <= idx < n and idx not in seen:
                order.append(idx)
                seen.add(idx)
        return order
