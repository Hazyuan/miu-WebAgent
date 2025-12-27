from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..prompts import PromptManager
from ..agents import PageExplorerAgent

logger = logging.getLogger(__name__)


class AnnotationPipeline:
    """
    Content enrichment (QA + action semantics) using prompt builders.
    """

    def __init__(
        self,
        prompt_manager: PromptManager,
        llm_client: Optional[Any] = None,
        qa_enabled: bool = False,
        page_tasks_enabled: bool = True,
        action_semantic_enabled: bool = True,
    ):
        self.pm = prompt_manager
        self.llm_client = llm_client
        self.call_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.qa_enabled = qa_enabled
        self.page_tasks_enabled = page_tasks_enabled
        self.action_semantic_enabled = action_semantic_enabled
        self.page_agent = PageExplorerAgent(llm_client, prompt_manager=self.pm) if llm_client else None

    def annotate_node(self, node: Dict[str, Any], axtree: str = "", dom: str = "") -> Dict[str, Any]:
        """Generate QA for a node."""
        out: Dict[str, Any] = {}
        # QA generation
        if self.qa_enabled:
            qa_builder = self.pm.get_builder("qa_generation")
            qa_messages = qa_builder.build_messages(url=node.get("url", ""), axtree=axtree, dom=dom)
            if self.llm_client:
                out["qa"] = self._chat(messages=qa_messages)
            else:
                logger.info("AnnotationPipeline (dry-run) QA for url=%s", node.get("url"))
                out["qa"] = []

        # Page tasks via PageExplorer-inspired agent
        try:
            if self.page_tasks_enabled:
                if self.page_agent:
                    out["page_tasks"] = self.page_agent.run(url=node.get("url", ""), axtree=axtree)
                else:
                    out["page_tasks"] = {"key_actions": [], "page_qa": []}
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Page task annotation failed for url=%s: %s", node.get("url"), exc)
        return out

    def annotate_edge(self, edge: Dict[str, Any], node_meta: Dict[str, Any]) -> Dict[str, Any]:
        """Generate semantic label for an edge/action."""
        if not self.action_semantic_enabled:
            return {}
        builder = self.pm.get_builder("action_semantic")
        if not self.llm_client:
            logger.info("AnnotationPipeline (dry-run) semantic for edge %s->%s", edge.get("from"), edge.get("to"))
            return {"semantic": ""}
        action_template = edge.get("action_template") or edge.get("label") or ""
        element_text = node_meta.get("action_desc_parent") or node_meta.get("action_desc") or ""
        axtree = node_meta.get("ax_tree_text") or ""
        messages = builder.build_messages(
            current_url=node_meta.get("url", ""),
            action_template=action_template,
            element_text=element_text,
            target_url=node_meta.get("target_url", "") or "",
            axtree=axtree,
        )
        resp = self._chat(messages=messages)
        return {"semantic": resp}

    def _chat(self, messages: list) -> Any:
        resp = self.llm_client.chat.completions.create(
            model=getattr(self.llm_client, "model", None) or "gpt-4o-mini",
            messages=messages,
            response_format={"type": "json_object"},
        )
        self.call_count += 1
        usage = getattr(resp, "usage", None)
        if usage:
            pt = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else 0)
            ct = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else 0)
            self.total_prompt_tokens += int(pt or 0)
            self.total_completion_tokens += int(ct or 0)
        return resp.choices[0].message.content if resp.choices else ""
