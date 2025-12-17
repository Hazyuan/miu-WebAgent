"""
Compatibility shim. Interaction extraction now lives under webtraverse.extractors.elements.
"""

from .extractors.elements import Interaction, extract_interactions
from .core.fingerprint import fingerprint_dom

__all__ = ["Interaction", "extract_interactions", "fingerprint_dom"]
