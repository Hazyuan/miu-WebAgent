from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Iterable

from .costs import estimate_cost


@dataclass
class UsageSummary:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    call_count: int = 0
    estimated_cost: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _maybe_get(obj: Any, attr: str) -> int:
    try:
        return int(getattr(obj, attr, 0) or 0)
    except Exception:
        return 0


def collect_usage(model: str, components: Iterable[Any]) -> UsageSummary:
    """
    Aggregate token usage across multiple components (policy, annotator, etc.).
    Each component is expected to expose total_prompt_tokens, total_completion_tokens, call_count.
    """
    pt = 0
    ct = 0
    calls = 0
    for comp in components:
        if comp is None:
            continue
        pt += _maybe_get(comp, "total_prompt_tokens")
        ct += _maybe_get(comp, "total_completion_tokens")
        calls += _maybe_get(comp, "call_count")
    return UsageSummary(
        prompt_tokens=pt,
        completion_tokens=ct,
        call_count=calls,
        estimated_cost=estimate_cost(model, pt, ct),
    )


__all__ = ["UsageSummary", "collect_usage"]
