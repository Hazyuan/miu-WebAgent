from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..agents import ActionSelectorAgent
from ..extractors import Interaction
from ..llm.client import LLMClient
from ..prompts.builders import ActionSelectionPromptBuilder


@dataclass
class LLMActionPolicy:
    """
    LLM-driven action selector that ranks interactions for fine-grained exploration.
    """

    model: str = "gpt-4o-mini"
    per_page: int = 6
    temperature: float = 0.2
    prompt_builder: Optional[ActionSelectionPromptBuilder] = None
    agent: Optional[ActionSelectorAgent] = None
    call_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    last_prompt_messages: Optional[List[Dict[str, Any]]] = None
    last_raw_response: Optional[str] = None

    def _ensure_agent(self):
        if self.agent:
            return
        client = LLMClient(model=self.model, temperature=self.temperature)
        builder = self.prompt_builder or ActionSelectionPromptBuilder()
        self.agent = ActionSelectorAgent(llm_client=client, prompt_builder=builder)

    def rank(
        self,
        page_summary: str,
        interactions: List[Interaction],
        page_url: Optional[str] = None,
        selection_context: Optional[Dict[str, Any]] = None,
    ) -> List[Interaction]:
        if not interactions:
            return []
        self._ensure_agent()
        phase = ""
        if selection_context and isinstance(selection_context, dict):
            phase = selection_context.get("phase") or ""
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
        node_trace = []
        if selection_context and isinstance(selection_context.get("node_trace"), list):
            node_trace = selection_context.get("node_trace")
        axtree_text = None
        if selection_context and isinstance(selection_context.get("axtree_text"), str):
            axtree_text = selection_context.get("axtree_text")
        idxs = self.agent.select_indexes(
            page_url=page_url or "",
            node_trace=node_trace,
            interactions=payload,
            selection_context=selection_context or {},
            axtree_text=axtree_text,
            top_k=self.per_page,
            phase=phase,
        )
        self.last_prompt_messages = self.agent.last_prompt_messages
        self.last_raw_response = self.agent.last_raw_response
        self._sync_usage()
        ranked: List[Interaction] = []
        for idx in idxs:
            if 0 <= idx < len(interactions):
                ranked.append(interactions[idx])
            if len(ranked) >= self.per_page:
                break
        return ranked or interactions[: self.per_page]

    def _sync_usage(self) -> None:
        if not self.agent:
            return
        usage = self.agent.llm_client.token_usage
        self.call_count = usage.call_count
        self.total_prompt_tokens = usage.prompt_tokens
        self.total_completion_tokens = usage.completion_tokens
