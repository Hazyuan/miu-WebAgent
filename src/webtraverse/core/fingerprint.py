from __future__ import annotations

import hashlib

from bs4 import BeautifulSoup

from .text import normalize_text
from .accessibility import normalize_axtree_for_hash


def fingerprint_dom(html: str) -> str:
    """
    Build a stable fingerprint by stripping scripts/styles and hashing text + attributes.
    """
    soup = BeautifulSoup(html or "", "html.parser")
    for tag_name in ("script", "style"):
        for tag in soup.find_all(tag_name):
            tag.decompose()
    text = normalize_text(soup.get_text(" ", strip=True))
    attrs = []
    for tag in soup.find_all(True):
        attrs.extend(f"{tag.name}:{sorted(tag.attrs.keys())}")
    payload = (text + "|" + "|".join(attrs)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fingerprint_axtree(axtree_text: str) -> str:
    """
    Build a stable fingerprint for accessibility tree text.
    """
    normalized = normalize_text(normalize_axtree_for_hash(axtree_text or ""))
    payload = normalized.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
