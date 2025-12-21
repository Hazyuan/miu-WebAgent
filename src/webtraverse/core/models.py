from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .observation import Observation


@dataclass
class ActionSpec:
    """
    Standardized action schema for exploration/replay.
    Prefers stable ax_id when available, falls back to selector/description.
    """

    action_type: str  # click | type | navigate
    label: str
    selector: str | None = None
    target_url: str | None = None
    text_hint: str | None = None
    ax_id: str | None = None
    raw_description: str | None = None

    @classmethod
    def from_interaction(cls, interaction: Any) -> "ActionSpec":
        return cls(
            action_type=getattr(interaction, "action_type", ""),
            label=_prefer_label(
                ax_id=getattr(interaction, "ax_id", None),
                description=getattr(interaction, "description", None),
                selector=getattr(interaction, "selector", None),
            ),
            selector=getattr(interaction, "selector", None),
            target_url=getattr(interaction, "target_url", None),
            text_hint=getattr(interaction, "text_hint", None),
            ax_id=getattr(interaction, "ax_id", None),
            raw_description=getattr(interaction, "description", None),
        )

    def to_template(self, template_format: str | None = None) -> str:
        """
        Render a human-readable (and reproducible) action template.

        template_format:
            - "browsergym": click('123'), fill('123','text')   (default legacy)
            - "axtree":     click [123], type [123] [text] [0] (ScriptEnv-style)
            - other/None:   fall back to browsergym format
        """
        fmt = (template_format or "browsergym").lower()
        label = (self.label or "target").replace("'", "\"")[:120]
        text_value = (self.text_hint or "").replace("'", "\"")

        if fmt in {"axtree", "ax"}:
            if self.action_type == "click":
                return f"click [{label}]"
            if self.action_type == "type":
                return f"type [{label}] [{text_value}] [0]"
            if self.action_type == "navigate":
                return f"goto [{self.target_url or label}]"
            return f"{self.action_type} [{label}]"

        # default/browsergym style
        if self.action_type == "click":
            return f"click('{label}')"
        if self.action_type == "type":
            return f"fill('{label}','{text_value}')"
        if self.action_type == "navigate":
            return f"goto('{self.target_url or label}')"
        return f"{self.action_type}:{label}"

    def to_edge_label(self, template_format: str | None = None) -> str:
        return self.to_template(template_format)


@dataclass
class State:
    """
    Wrapper for an observation with depth and parent linkage info.
    """

    observation: Observation
    depth: int
    parent_id: Optional[int] = None
    action_from_parent: Optional[ActionSpec] = None
    trace: list[str] = field(default_factory=list)


def _prefer_label(ax_id: str | None, description: str | None, selector: str | None) -> str:
    if ax_id:
        return str(ax_id)
    if description:
        return str(description)
    return str(selector or "target")
