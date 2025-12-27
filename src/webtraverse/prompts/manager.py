from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import json

from .builders import (
    QAAnnotationPromptBuilder,
    ActionSemanticPromptBuilder,
    TaskSynthesisPromptBuilder,
    PageTasksPromptBuilder,
    CategorySelectionPromptBuilder,
    PlanSynthesisPromptBuilder,
    ThoughtSynthesisPromptBuilder,
    AtomicSynthesisPromptBuilder,
)


@dataclass
class PromptManager:
    """
    Prompt builder registry with optional text overrides.
    """

    prompts_dir: Path
    overrides: Optional[Dict[str, Any]] = None  # name -> (str | {site: str, default: str})
    site: Optional[str] = None  # optional site key for overrides

    def _override_for(self, name: str) -> Optional[Any]:
        if self.overrides and name in self.overrides:
            ov = self.overrides[name]
            if isinstance(ov, dict):
                if self.site and self.site in ov:
                    return ov[self.site]
                if "default" in ov:
                    return ov["default"]
            elif isinstance(ov, str):
                return ov
        json_path = self.prompts_dir / f"{name}.json"
        if json_path.exists():
            try:
                return json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                return None
        path = self.prompts_dir / f"{name}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return None

    def _load_site_guidance(self) -> Dict[str, Any]:
        guidance_path = self.prompts_dir / "explore_guidance.json"
        if not guidance_path.exists():
            return {}
        try:
            data = json.loads(guidance_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        if self.site and self.site in data:
            return data.get(self.site) or {}
        if "default" in data:
            return data.get("default") or {}
        return {}

    def get_builder(self, name: str):
        override = self._override_for(name)
        if name == "qa_generation":
            return QAAnnotationPromptBuilder(system_override=override)
        if name == "action_semantic":
            return ActionSemanticPromptBuilder(system_override=override)
        if name == "task_synthesis":
            return TaskSynthesisPromptBuilder(system_override=override)
        if name == "page_tasks":
            return PageTasksPromptBuilder(system_override=override)
        if name == "category_selection":
            site_guidance = self._load_site_guidance()
            return CategorySelectionPromptBuilder(system_override=override, site_guidance=site_guidance)
        if name == "plan_synthesis":
            return PlanSynthesisPromptBuilder(system_override=override)
        if name == "thought_synthesis":
            return ThoughtSynthesisPromptBuilder(system_override=override)
        if name == "atomic_synthesis" or name.startswith("atomic_"):
            return AtomicSynthesisPromptBuilder(system_override=override)
        raise ValueError(f"Unknown prompt builder name: {name}")

    @classmethod
    def from_root(cls, root: Path, overrides_path: Optional[Path] = None, site: Optional[str] = None) -> "PromptManager":
        overrides = None
        if overrides_path and overrides_path.exists():
            try:
                overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
            except Exception:
                overrides = None
        return cls(prompts_dir=root / "prompts" / "templates", overrides=overrides, site=site)
