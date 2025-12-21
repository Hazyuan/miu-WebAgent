"""
Outward tree search for HTML pages starting from a base URL.

Exposes core models and helpers; optional drivers are imported lazily to avoid hard deps.
"""

from .core import Observation, ReplayGraph, GraphNode, fingerprint_dom
from .extractors import extract_interactions, Interaction
from .policy import LLMPolicy, HeuristicPolicy, CategoryLLMPolicy
from .pipeline import ReplayTreeExplorer

# Optional: BrowserGym/Playwright drivers may be unavailable in minimal installs.
try:  # pragma: no cover - optional dependency
    from .drivers import BrowserGymRunner  # type: ignore
except Exception:  # pragma: no cover
    BrowserGymRunner = None  # type: ignore

__all__ = [
    "ReplayGraph",
    "GraphNode",
    "ReplayTreeExplorer",
    "BrowserGymRunner",
    "Observation",
    "extract_interactions",
    "Interaction",
    "LLMPolicy",
    "HeuristicPolicy",
    "CategoryLLMPolicy",
    "fingerprint_dom",
]
