from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from webtraverse.prompts import PromptManager


@dataclass
class PageExplorerAgent:
    """
    Lightweight, single-call PageExplorer-inspired component.
    Given URL + AXTree, produce key_actions + page_qa metadata.
    """

    llm_client: Any
    model: str = "gpt-4o-mini"
    prompt_manager: PromptManager | None = None

    def build_messages(self, url: str, axtree: str) -> list[dict]:
        if not self.prompt_manager:
            raise ValueError("PromptManager is required for PageExplorerAgent")
        builder = self.prompt_manager.get_builder("page_tasks")
        return builder.build_messages(url=url, axtree=axtree)

    def run(self, url: str, axtree: str) -> dict:
        messages = self.build_messages(url=url, axtree=axtree)
        resp = self.llm_client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content if resp.choices else "{}"
        try:
            return json.loads(content)
        except Exception:
            return {}
