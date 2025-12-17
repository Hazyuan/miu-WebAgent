from __future__ import annotations

from bs4 import BeautifulSoup


def build_selector(tag) -> str:
    """
    Build a reasonably stable CSS selector.
    Prefers id/data-testid/name, otherwise falls back to nth-of-type.
    """
    if not tag:
        return ""
    tag_name = tag.name
    attrs = tag.attrs or {}
    for key in ("id", "data-testid", "name", "aria-label"):
        value = attrs.get(key)
        if value:
            return f"{tag_name}[{key}='{value}']"
    classes = attrs.get("class")
    if classes:
        cls = ".".join(classes)
        return f"{tag_name}.{cls}"
    # fallback to nth-of-type to keep selector deterministic
    index = 1
    if tag.parent:
        siblings = [t for t in tag.parent.find_all(tag_name, recursive=False)]
        for i, sib in enumerate(siblings, 1):
            if sib is tag:
                index = i
                break
    return f"{tag_name}:nth-of-type({index})"
