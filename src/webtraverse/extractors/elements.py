from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from ..core import build_selector, fingerprint_dom, normalize_text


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
_URL_PATTERN = re.compile(r"url:\s*(\S+)", re.IGNORECASE)

def extract_interactions_ax(
    ax_nodes: Optional[List[dict]],
    max_candidates: int = 200,
) -> List["Interaction"]:
    """
    Build interactions directly from AX nodes (for ScriptEnv). Only set ax_id when present.
    """
    if not ax_nodes:
        return []
    interactions: List[Interaction] = []
    click_roles = {"link", "button", "menuitem", "tab", "checkbox", "radio"}
    type_roles = {"textbox", "combobox", "searchbox", "spinbutton"}
    for node in ax_nodes:
        role = normalize_text(node.get("role") or "").lower()
        name = normalize_text(node.get("name") or "")
        ax_id = node.get("id") or node.get("nid")
        text = node.get("text") or ""
        target_url = None
        if text:
            match = _URL_PATTERN.search(text)
            if match:
                target_url = match.group(1).strip()
        if not ax_id:
            continue
        if role in click_roles:
            desc = name or role or f"node-{ax_id}"
            interactions.append(
                Interaction(
                    action_type="click",
                    selector="",  # ScriptEnv uses ax_id; selector unused.
                    description=desc,
                    target_url=target_url,
                    text_hint=None,
                    ax_id=str(ax_id),
                    score=1.0 + min(len(desc.split()), 6) * 0.5,
                )
            )
        if role in type_roles:
            desc = name or role or f"field-{ax_id}"
            interactions.append(
                Interaction(
                    action_type="type",
                    selector="",
                    description=desc,
                    target_url=None,
                    text_hint=desc,
                    ax_id=str(ax_id),
                    score=1.5 + min(len(desc.split()), 6) * 0.5,
                )
            )
    interactions.sort(key=lambda i: i.score, reverse=True)
    return interactions[:max_candidates]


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
        # 1) exact name match
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            role = (node.get("role") or "").lower()
            if role_whitelist and role not in role_whitelist:
                continue
            if name and name == desc_norm:
                return str(node.get("id"))
        # 2) substring match
        for node in ax_nodes:
            name = normalize_text(node.get("name") or "").lower()
            if name and name in desc_norm:
                return str(node.get("id"))
        # no confident match; avoid attaching arbitrary ax_id
        return None

    for inter in interactions:
        inter.ax_id = _match_ax_id(inter.description, inter.action_type)

    interactions.sort(key=lambda i: i.score, reverse=True)
    return interactions[:max_candidates]
