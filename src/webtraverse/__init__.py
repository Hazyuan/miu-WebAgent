"""
Outward tree search for HTML pages starting from a base URL.

This package exposes:
- ReplayGraph: lightweight graph representation of explored pages.
- BrowserGymRunner: thin wrapper over BrowserGym openended env.
- extract_interactions: heuristics for clickable and fillable elements.
- ReplayTreeExplorer: orchestration loop that builds the replay graph.
"""

from .core import Observation, ReplayGraph, GraphNode, fingerprint_dom
from .drivers import BrowserGymRunner
from .extractors import extract_interactions, Interaction
from .policy import LLMPolicy, HeuristicPolicy, CategoryLLMPolicy
from .pipeline import ReplayTreeExplorer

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
