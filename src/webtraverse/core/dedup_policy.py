from __future__ import annotations

from typing import Callable

from .fingerprint import fingerprint_dom, fingerprint_axtree


def resolve_fingerprint(dedup_mode: str) -> Callable[[object], str]:
    """
    Return a fingerprint function based on dedup_mode.
    The function accepts an observation object with .html and optional .ax_tree_text.
    """
    mode = (dedup_mode or "").lower()

    def _fp_dom(obs) -> str:
        return fingerprint_dom(getattr(obs, "html", "") or "")

    def _fp_axtree(obs) -> str:
        axtree_text = getattr(obs, "ax_tree_text", None)
        if axtree_text:
            return fingerprint_axtree(axtree_text)
        return fingerprint_dom(getattr(obs, "html", "") or "")

    if mode == "axtree":
        return _fp_axtree
    return _fp_dom


__all__ = ["resolve_fingerprint"]
