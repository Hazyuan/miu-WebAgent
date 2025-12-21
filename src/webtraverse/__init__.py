"""
Outward tree search for HTML pages starting from a base URL.

This package exposes:
- ReplayGraph: lightweight graph representation of explored pages.
- BrowserGymRunner: thin wrapper over BrowserGym openended env.
- extract_interactions: heuristics for clickable and fillable elements.
- ReplayTreeExplorer: orchestration loop that builds the replay graph.
"""

from .core import Observation, ReplayGraph, GraphNode, fingerprint_dom
try:
    from .drivers import BrowserGymRunner
except Exception:  # optional dependency (playwright/browsergym) may be missing in lightweight environments
    BrowserGymRunner = None
from .extractors import extract_interactions, Interaction
from .policy import LLMPolicy, HeuristicPolicy, CategoryLLMPolicy
try:
    from .pipeline import ReplayTreeExplorer
except Exception:  # optional dependency: pipeline may pull in drivers that require extra installs
    ReplayTreeExplorer = None

__all__ = [
    "ReplayGraph",
    "GraphNode",
    "Observation",
    "extract_interactions",
    "Interaction",
    "LLMPolicy",
    "HeuristicPolicy",
    "CategoryLLMPolicy",
    "fingerprint_dom",
]

if ReplayTreeExplorer is not None:
    __all__.append("ReplayTreeExplorer")
if BrowserGymRunner is not None:
    __all__.append("BrowserGymRunner")
