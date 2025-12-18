from __future__ import annotations

"""
Helpers for estimating OpenAI Chat Completions cost.
Prices are per 1K tokens and should be updated when OpenAI publishes changes.
"""

from typing import Optional

PRICING_PER_1K = {
    # May 2024 pricing
    "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    "gpt-4o": {"prompt": 0.005, "completion": 0.015},
    # Legacy GPT-4
    "gpt-4": {"prompt": 0.03, "completion": 0.06},
    # Placeholder for GPT-5 until official pricing is published
    "gpt-5": {"prompt": 0.005, "completion": 0.015},
}


def _match_model(model: str) -> Optional[str]:
    name = (model or "").lower()
    for key in PRICING_PER_1K:
        if key in name:
            return key
    return None


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """
    Rough USD cost estimate using per-1K token pricing.
    Returns 0.0 if the model is unknown.
    """
    key = _match_model(model)
    if not key:
        return 0.0
    rate = PRICING_PER_1K[key]
    return (prompt_tokens / 1000.0) * rate["prompt"] + (completion_tokens / 1000.0) * rate["completion"]


__all__ = ["estimate_cost", "PRICING_PER_1K"]
