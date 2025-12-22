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

    def to_template(self) -> str:
        label = (self.ax_id or self.label or "target").replace("'", "\"")[:120]
        if self.action_type == "click":
            return f"click [{label}]"
        if self.action_type == "type":
            content = (self.text_hint or "").replace("'", "\"")[:120]
            return f"type [{label}] [{content}] [0]"
        if self.action_type == "navigate":
            return f"goto [{self.target_url or label}]"
        return f"{self.action_type} [{label}]"

    def to_edge_label(self) -> str:
        return self.to_template()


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
