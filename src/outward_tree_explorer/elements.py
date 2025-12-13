from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup


CLICK_TAGS = {"a", "button"}
BUTTON_TYPES = {
    "button",
    "submit",
    "reset",
    "image",
    "file",
}
TEXT_INPUT_TYPES = {
    "text",
    "search",
    "email",
    "url",
    "tel",
    "password",
    "number",
}


@dataclass
class Interaction:
    """Actionable UI element discovered on a page."""

    action_type: str  # "click" or "type" or "navigate"
    selector: str
    description: str
    target_url: Optional[str] = None
    text_hint: Optional[str] = None
    ax_id: Optional[str] = None
    score: float = 0.0


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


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


def _score_interaction(tag) -> float:
    """Lightweight heuristic: prefer visible text and semantically strong tags."""
    tag_name = tag.name.lower()
    text = normalize_text(tag.get_text(" ", strip=True))
    score = 0.0
    if text:
        score += min(len(text.split()), 6) * 0.5
    if tag_name in ("button",):
        score += 2.0
    if tag_name == "a":
        score += 1.5
    if tag.attrs.get("role") == "button":
        score += 1.0
    if tag.attrs.get("aria-label"):
        score += 0.5
    return score


def extract_interactions(
    html: str,
    base_url: str,
    max_candidates: int = 50,
    ax_nodes: Optional[List[dict]] = None,
) -> List[Interaction]:
    """
    Find clickable and fillable elements on the page.

    Returns candidates sorted by heuristic score.
    """
    soup = BeautifulSoup(html or "", "html.parser")
    interactions: List[Interaction] = []

    # Clickables: anchors, buttons, role=button, click handlers, tabbables
    clickable_tags = soup.find_all(
        lambda t: (
            t.name in CLICK_TAGS
            or t.attrs.get("role") == "button"
            or t.attrs.get("onclick") is not None
            or t.attrs.get("tabindex") is not None
            or (t.name == "input" and (t.attrs.get("type") or "").lower() in BUTTON_TYPES)
        )
    )
    for tag in clickable_tags:
        selector = build_selector(tag)
        text = normalize_text(tag.get_text(" ", strip=True) or tag.attrs.get("aria-label") or "")
        href = tag.attrs.get("href")
        target_url = urljoin(base_url, href) if href else None
        interactions.append(
            Interaction(
                action_type="click",
                selector=selector,
                description=text or selector,
                target_url=target_url,
                score=_score_interaction(tag),
            )
        )

    # Fillable: text-like inputs, textarea, contenteditable
    fillables = soup.find_all(
        lambda t: (
            (t.name == "input" and (t.attrs.get("type") or "").lower() in TEXT_INPUT_TYPES)
            or t.name == "textarea"
            or t.attrs.get("contenteditable") in ("true", "True", True)
        )
    )
    for tag in fillables:
        selector = build_selector(tag)
        label = tag.attrs.get("placeholder") or tag.attrs.get("aria-label") or ""
        label = label or normalize_text(tag.get_text(" ", strip=True))
        interactions.append(
            Interaction(
                action_type="type",
                selector=selector,
                description=label or selector,
                text_hint=label or None,
                score=_score_interaction(tag) + 0.5,
            )
        )

    # match to accessibility nodes (if provided) to attach ax_id
    def _match_ax_id(desc: str, action_type: str) -> Optional[str]:
        if not ax_nodes:
            return None
        desc_norm = normalize_text(desc).lower()
        role_whitelist = {
            "click": {"link", "button", "menuitem", "tab", "checkbox", "radio"},
            "type": {"textbox", "combobox", "searchbox", "spinbutton"},
        }.get(action_type, set())
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            role = (node.get("role") or "").lower()
            if role_whitelist and role not in role_whitelist:
                continue
            if name and name == desc_norm:
                return str(node.get("id"))
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            if name and name in desc_norm:
                return str(node.get("id"))
        return None

    for inter in interactions:
        inter.ax_id = _match_ax_id(inter.description, inter.action_type)

    interactions.sort(key=lambda i: i.score, reverse=True)
    return interactions[:max_candidates]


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
