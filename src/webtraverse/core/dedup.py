from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Set
from urllib.parse import urlparse, urlunparse


def canonicalize_url(url: str) -> str:
    """Normalize URL by removing fragments and sorting out trailing slashes."""
    parsed = urlparse(url or "")
    clean_path = parsed.path or "/"
    if clean_path != "/" and clean_path.endswith("/"):
        clean_path = clean_path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, clean_path, "", "", ""))


@dataclass
class Deduper:
    """
    Tracks visited URLs and DOM hashes to prevent re-exploring the same states.
    dedup_mode:
      - "dom": only DOM hash (default)
      - "url": only canonical URL
      - "both": skip if either URL or DOM hash seen
      - "axtree": only AXTree hash (callers pass the AXTree hash as dom_hash)
    """

    dedup_mode: str = "dom"
    seen_urls: Set[str] = field(default_factory=set)
    seen_dom_hashes: Set[str] = field(default_factory=set)
    url_to_dom: Dict[str, str] = field(default_factory=dict)

    def mark(self, url: str, dom_hash: str) -> None:
        canon = canonicalize_url(url)
        self.seen_urls.add(canon)
        self.seen_dom_hashes.add(dom_hash)
        self.url_to_dom[canon] = dom_hash

    def should_skip(self, url: str, dom_hash: str) -> bool:
        canon = canonicalize_url(url)
        if self.dedup_mode == "url":
            return canon in self.seen_urls
        if self.dedup_mode == "both":
            return dom_hash in self.seen_dom_hashes or canon in self.seen_urls
        if self.dedup_mode == "axtree":
            return dom_hash in self.seen_dom_hashes
        # default: dom
        return dom_hash in self.seen_dom_hashes
