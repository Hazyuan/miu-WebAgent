from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..extractors import Interaction


@dataclass
class HeuristicPolicy:
    """
    Simple policy that keeps the top-N interactions by heuristic score.
    """

    per_page: int = 6

    def rank(self, page_summary: str, interactions: List[Interaction], **_: object) -> List[Interaction]:
        return interactions[: self.per_page]
