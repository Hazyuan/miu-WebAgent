from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    call_count: int = 0

    def update(self, usage: Any):
        if not usage:
            return
        pt = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else 0)
        ct = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else 0)
        self.prompt_tokens += int(pt or 0)
        self.completion_tokens += int(ct or 0)
        self.call_count += 1


@dataclass
class LLMClient:
    """
    Thin OpenAI client wrapper with retry + token stats.
    """

    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    client_factory: Optional[Callable[[], Any]] = None
    _client: Any = field(default=None, init=False, repr=False)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    max_retry: int = 2
    retry_delay: float = 1.0

    def _ensure_client(self):
        if self._client is not None:
            return
        if self.client_factory:
            self._client = self.client_factory()
        else:
            from openai import OpenAI

            self._client = OpenAI()

    def chat(self, messages: List[Dict[str, Any]], response_format: Optional[Dict[str, Any]] = None) -> str:
        self._ensure_client()
        last_err = None
        delay = self.retry_delay
        for attempt in range(self.max_retry + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=messages,
                    response_format=response_format or {"type": "json_object"},
                )
                self.token_usage.update(getattr(resp, "usage", None))
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_err = exc
                logger.warning("LLMClient call failed (attempt %d/%d): %s", attempt + 1, self.max_retry + 1, exc)
                if attempt < self.max_retry:
                    asyncio.sleep(delay)
                    delay *= 2
        raise last_err or RuntimeError("LLMClient call failed")
