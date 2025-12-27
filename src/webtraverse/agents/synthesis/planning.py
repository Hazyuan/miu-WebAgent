from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .base import BasePlanSynthesizer, BaseThoughtSynthesizer

logger = logging.getLogger(__name__)


def _default_plan_output(metadata: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": metadata.get("task") or "Unknown task",
        "global_plan": metadata.get("global_plan") or "",
        "role": metadata.get("role") or metadata.get("persona") or "Neutral role",
        "persona": metadata.get("persona") or metadata.get("role") or "Neutral role",
        "is_success": metadata.get("is_success"),
        "provenance": metadata.get("provenance") or {},
    }


def _merge_plan(plan: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(fallback)
    merged.update({k: v for k, v in plan.items() if v is not None})
    global_plan = merged.get("global_plan")
    if isinstance(global_plan, list):
        merged["global_plan"] = "\n".join(str(step) for step in global_plan if step is not None)
    elif global_plan is None:
        merged["global_plan"] = ""
    return merged


@dataclass
class CompositePlanSynthesizer(BasePlanSynthesizer):
    """
    Reverse-engineer task/role/global plan from full trace + role hints.
    """

    def run(self, trace_summary: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        role_cfg = metadata.get("role_config") or metadata.get("vibe") or {}
        final_hint = metadata.get("final_hint") or ""
        fallback = _default_plan_output(metadata)
        if not self.prompt_builder:
            logger.warning("CompositePlanSynthesizer missing prompt_builder; returning fallback.")
            return fallback
        messages = self.prompt_builder.build_messages(
            trace_summary=trace_summary,
            final_hint=final_hint,
            vibe=role_cfg,
            domain=metadata.get("domain") or "",
            plan_pool_size=int(metadata.get("plan_pool_size") or 1),
        )
        plan = self._chat_json(messages)
        return _merge_plan(plan, fallback)


@dataclass
class CompositeThoughtSynthesizer(BaseThoughtSynthesizer):
    """
    Plan-aware reasoning for a single step given role/task/global_plan.
    """

    def run(self, plan_context: Dict[str, Any], obs: str, action: Dict[str, Any], history: List[Dict[str, Any]]) -> Dict[str, Any]:
        fallback = {
            "current_plan": "",
            "current_plan_step": "",
            "observation_summary": "",
            "reasoning": "",
            "thought": "",
            "low_level_instruction": "",
            "action": action,
        }
        if not self.prompt_builder:
            logger.warning("CompositeThoughtSynthesizer missing prompt_builder; returning fallback.")
            return fallback
        messages = self.prompt_builder.build_messages(
            plan_context=plan_context or {},
            obs=obs or "",
            action=action or {},
            history=history or [],
        )
        result = self._chat_json(messages)
        merged = dict(fallback)
        merged.update({k: v for k, v in result.items() if v is not None})
        if "action" not in merged:
            merged["action"] = action
        return merged
