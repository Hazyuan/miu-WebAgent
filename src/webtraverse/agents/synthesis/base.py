from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ...llm.client import LLMClient

logger = logging.getLogger(__name__)


def _safe_json_loads(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except Exception:
        return {}


@dataclass
class BasePlanSynthesizer(ABC):
    """
    Macro-level synthesizer: infer task/persona/global plan from a trajectory summary.
    """

    config: Dict[str, Any]
    llm_client: Optional[LLMClient] = None
    prompt_builder: Any = None
    token_usage: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.llm_client is None and not self.config.get("dry_run"):
            model = self.config.get("model") or "gpt-4o-mini"
            self.llm_client = LLMClient(model=model)

    @abstractmethod
    def run(self, trace_summary: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def _chat_json(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.config.get("dry_run"):
            return {}
        if not self.llm_client:
            logger.warning("PlanSynthesizer llm_client missing; returning empty result.")
            return {}
        try:
            raw = self.llm_client.chat(
                messages,
                response_format={"type": "json_object"},
                caller=self.__class__.__name__,
            )
            return _safe_json_loads(raw or "{}")
        except Exception as exc:
            logger.warning("PlanSynthesizer call failed: %s", exc)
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


@dataclass
class BaseThoughtSynthesizer(ABC):
    """
    Micro-level synthesizer: reason about one step given plan context and observation.
    """

    config: Dict[str, Any]
    llm_client: Optional[LLMClient] = None
    prompt_builder: Any = None
    token_usage: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.llm_client is None and not self.config.get("dry_run"):
            model = self.config.get("model") or "gpt-4o-mini"
            self.llm_client = LLMClient(model=model)

    @abstractmethod
    def run(self, plan_context: Dict[str, Any], obs: str, action: Dict[str, Any], history: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError

    def _chat_json(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.config.get("dry_run"):
            return {}
        if not self.llm_client:
            logger.warning("ThoughtSynthesizer llm_client missing; returning empty result.")
            return {}
        try:
            raw = self.llm_client.chat(
                messages,
                response_format={"type": "json_object"},
                caller=self.__class__.__name__,
            )
            return _safe_json_loads(raw or "{}")
        except Exception as exc:
            logger.warning("ThoughtSynthesizer call failed: %s", exc)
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
