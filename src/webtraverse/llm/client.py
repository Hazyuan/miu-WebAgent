from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .costs import estimate_cost

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    call_count: int = 0
    estimated_cost: float = 0.0

    def update(self, usage: Any, model: str = ""):
        if not usage:
            return
        pt = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else 0)
        ct = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else 0)
        pt = int(pt or 0)
        ct = int(ct or 0)
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.call_count += 1
        if model:
            self.estimated_cost += estimate_cost(model, pt, ct)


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
    last_request_messages: Optional[List[Dict[str, Any]]] = field(default=None, init=False, repr=False)
    last_response_text: Optional[str] = field(default=None, init=False, repr=False)
    last_response_format: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)
    last_model: Optional[str] = field(default=None, init=False, repr=False)
    last_error: Optional[str] = field(default=None, init=False, repr=False)
    last_caller: Optional[str] = field(default=None, init=False, repr=False)
    debug_dir: Optional[str] = "outputs/llm_debug"
    debug_keep: int = 5
    _debug_history: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def _ensure_client(self):
        if self._client is not None:
            return
        if self.client_factory:
            self._client = self.client_factory()
        else:
            from openai import OpenAI

            self._client = OpenAI()

    def chat(
        self,
        messages: List[Dict[str, Any]],
        response_format: Optional[Dict[str, Any]] = None,
        caller: Optional[str] = None,
    ) -> str:
        self._ensure_client()
        last_err = None
        delay = self.retry_delay
        chosen_format = response_format if response_format is not None else {"type": "json_object"}
        if not self._supports_response_format():
            chosen_format = None
        self.last_request_messages = copy.deepcopy(messages)
        self.last_response_text = None
        self.last_response_format = chosen_format
        self.last_model = self.model
        self.last_error = None
        self.last_caller = caller
        for attempt in range(self.max_retry + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    messages=messages,
                    response_format=chosen_format,
                )
                self.token_usage.update(getattr(resp, "usage", None), model=self.model)
                self.last_response_text = resp.choices[0].message.content or ""
                self._record_debug(messages, self.last_response_text, None)
                return self.last_response_text
            except Exception as exc:
                last_err = exc
                self.last_error = str(exc)
                logger.warning("LLMClient call failed (attempt %d/%d): %s", attempt + 1, self.max_retry + 1, exc)
                if attempt < self.max_retry:
                    time.sleep(delay)
                    delay *= 2
        self._record_debug(messages, None, self.last_error or str(last_err or "unknown error"))
        raise last_err or RuntimeError("LLMClient call failed")

    def get_last_debug(self) -> Dict[str, Any]:
        return {
            "caller": self.last_caller,
            "model": self.last_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": self.last_response_format,
            "messages": self.last_request_messages,
            "response_text": self.last_response_text,
            "error": self.last_error,
        }

    def _record_debug(self, messages: List[Dict[str, Any]], response_text: Optional[str], error: Optional[str]) -> None:
        if not self.debug_dir:
            return
        entry = {
            "ts": time.time(),
            "caller": self.last_caller,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": self.last_response_format,
            "messages": messages,
            "response_text": response_text,
            "error": error,
        }
        self._debug_history.append(entry)
        if self.debug_keep > 0 and len(self._debug_history) > self.debug_keep:
            self._debug_history = self._debug_history[-self.debug_keep :]
        try:
            path = Path(self.debug_dir)
            path.mkdir(parents=True, exist_ok=True)
            out_path = path / "llm_debug.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for item in self._debug_history:
                    f.write(json.dumps(item, ensure_ascii=False))
                    f.write("\n")
        except Exception as exc:
            logger.warning("Failed to write LLM debug log: %s", exc)

    def _supports_response_format(self) -> bool:
        """
        Older models (e.g., gpt-4) do not support response_format; skip to avoid 400.
        """
        name = (self.model or "").lower()
        if "gpt-4o" in name or "gpt-5" in name:
            return True
        if name.startswith("gpt-4"):
            return False
        return False
