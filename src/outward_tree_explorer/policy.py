from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

from .elements import Interaction


PolicyFn = Callable[[str, List[Interaction]], List[Interaction]]


@dataclass
class HeuristicPolicy:
    """
    Simple policy that keeps the top-N interactions by heuristic score.
    """

    per_page: int = 6

    def rank(self, page_summary: str, interactions: List[Interaction]) -> List[Interaction]:
        return interactions[: self.per_page]


@dataclass
class LLMPolicy:
    """
    LLM-driven policy that scores interactions using a provided model callable.

    The callable must accept a prompt string and return a list of integer indexes
    representing the preferred order, or a list of Interaction objects.
    """

    model_fn: Callable[[str], str]
    per_page: int = 6

    def rank(self, page_summary: str, interactions: List[Interaction]) -> List[Interaction]:
        prompt = self._build_prompt(page_summary, interactions)
        raw = self.model_fn(prompt)
        order = self._parse_ranking(raw, len(interactions))
        ranked = []
        for idx in order:
            if 0 <= idx < len(interactions):
                ranked.append(interactions[idx])
            if len(ranked) >= self.per_page:
                break
        # fallback to heuristic ordering if parsing failed
        return ranked or interactions[: self.per_page]

    def _build_prompt(self, page_summary: str, interactions: List[Interaction]) -> str:
        lines = [
            "You are ranking interactive elements for a web exploration agent.",
            "Return a list of indexes (0-based) in priority order for exploration.",
            f"Page summary: {page_summary or 'N/A'}",
            "Candidates:",
        ]
        for idx, inter in enumerate(interactions):
            lines.append(f"[{idx}] type={inter.action_type} text='{inter.description}' selector='{inter.selector}' target_url='{inter.target_url}'")
        lines.append("Respond with a comma-separated list of indexes, highest priority first.")
        return "\n".join(lines)

    def _parse_ranking(self, raw: str, n: int) -> List[int]:
        parts = str(raw).replace("[", "").replace("]", "").split(",")
        order: List[int] = []
        for part in parts:
            try:
                val = int(part.strip())
                if 0 <= val < n:
                    order.append(val)
            except ValueError:
                continue
        return order
