"""
Compatibility shim. Interaction extraction now lives under webtraverse.extractors.elements.
"""

from .extractors.elements import Interaction, extract_interactions_ax
from .core.fingerprint import fingerprint_dom

__all__ = ["Interaction", "extract_interactions_ax", "fingerprint_dom"]
