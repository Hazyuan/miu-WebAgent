from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ...llm.client import LLMClient


@dataclass
class AtomicSynthesizer:
    """
    Single-step atomic synthesizer (task/persona + thought + action) in one call.
    """

    config: Dict[str, Any]
    llm_client: Optional[LLMClient] = None
    prompt_builder: Any = None
    token_usage: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.llm_client is None and not self.config.get("dry_run"):
            model = self.config.get("model") or "gpt-4o-mini"
            self.llm_client = LLMClient(model=model)

    def _chat_json(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.config.get("dry_run"):
            return {}
        if not self.llm_client:
            return {}
        try:
            raw = self.llm_client.chat(
                messages,
                response_format={"type": "json_object"},
                caller=self.__class__.__name__,
            )
            import json

            return json.loads(raw or "{}")
        except Exception:
            return {}

    @property
    def total_prompt_tokens(self) -> int:
        usage = getattr(getattr(self, "llm_client", None), "token_usage", None)
        return int(getattr(usage, "prompt_tokens", 0) or 0)

    @property
    def total_completion_tokens(self) -> int:
        usage = getattr(getattr(self, "llm_client", None), "token_usage", None)
        return int(getattr(usage, "completion_tokens", 0) or 0)

    @property
    def call_count(self) -> int:
        usage = getattr(getattr(self, "llm_client", None), "token_usage", None)
        return int(getattr(usage, "call_count", 0) or 0)

    def run(self, obs: str, action: Dict[str, Any], history: List[Dict[str, Any]], metadata: Dict[str, Any]) -> Dict[str, Any]:
        fallback = {
            "task": metadata.get("objective") or "Single-step task",
            "persona": metadata.get("persona") or "Neutral agent",
            "observation_summary": "",
            "thought": "",
            "low_level_instruction": action.get("action_template_parent")
            or action.get("action_template")
            or action.get("action_desc_parent")
            or action.get("action_desc")
            or "",
            "action": action,
        }
        if not self.prompt_builder:
            return fallback
        messages = self.prompt_builder.build_messages(
            obs=obs or "",
            action=action or {},
            history=history or [],
            metadata=metadata or {},
        )
        result = self._chat_json(messages)
        merged = dict(fallback)
        merged.update({k: v for k, v in result.items() if v is not None})
        if "action" not in merged:
            merged["action"] = action
        return merged
