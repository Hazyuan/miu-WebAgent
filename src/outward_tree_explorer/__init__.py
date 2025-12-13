"""
Outward tree search for HTML pages starting from a base URL.

This package exposes:
- ReplayGraph: lightweight graph representation of explored pages.
- BrowserGymRunner: thin wrapper over BrowserGym openended env.
- extract_interactions: heuristics for clickable and fillable elements.
- ReplayTreeExplorer: orchestration loop that builds the replay graph.
"""

from .replay_tree import ReplayGraph, ReplayTreeExplorer
from .browsergym_runner import BrowserGymRunner, Observation
from .elements import extract_interactions, Interaction
from .policy import LLMPolicy, HeuristicPolicy

__all__ = [
    "ReplayGraph",
    "ReplayTreeExplorer",
    "BrowserGymRunner",
    "Observation",
    "extract_interactions",
    "Interaction",
    "LLMPolicy",
    "HeuristicPolicy",
]
