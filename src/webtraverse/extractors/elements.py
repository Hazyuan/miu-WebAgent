from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Optional

from bs4 import BeautifulSoup

from ..core import normalize_text
from ..core.selectors import build_selector


_URL_PATTERN = re.compile(r"url:\s*(\S+)", re.IGNORECASE)
_BAD_CHARS_RE = re.compile(r"[\uE000-\uF8FF\u0000-\u001F\u007F]")


def _normalize_dom_text(text: str) -> str:
    cleaned = normalize_text(text or "")
    cleaned = _BAD_CHARS_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()


def _make_text_selector(text: str) -> str:
    cleaned = _normalize_dom_text(text or "")
    if not cleaned:
        return ""
    return f"text={cleaned}"


def _build_xpath(tag) -> str:
    if not tag or not getattr(tag, "name", None):
        return ""
    parts = []
    cur = tag
    while cur is not None and getattr(cur, "name", None):
        name = cur.name
        if name == "[document]":
            break
        index = 1
        parent = cur.parent
        if parent is not None and getattr(parent, "find_all", None):
            siblings = [sib for sib in parent.find_all(name, recursive=False)]
            for i, sib in enumerate(siblings, 1):
                if sib is cur:
                    index = i
                    break
        parts.append(f"{name}[{index}]")
        cur = parent
    if not parts:
        return ""
    return "/" + "/".join(reversed(parts))


def _candidate_attr_texts(tag) -> List[str]:
    texts: List[str] = []
    if not tag:
        return texts
    for key in ("aria-label", "title", "placeholder", "alt", "value", "name"):
        val = tag.attrs.get(key)
        if val is None:
            continue
        if isinstance(val, list):
            val = " ".join(str(v) for v in val)
        norm = _normalize_dom_text(str(val))
        if norm:
            texts.append(norm)
    return texts


def _is_typable(tag) -> bool:
    if not tag or not getattr(tag, "name", None):
        return False
    if tag.name in {"textarea", "select"}:
        return True
    if tag.name == "input":
        input_type = (tag.attrs.get("type") or "").lower()
        return input_type not in {"button", "submit", "checkbox", "radio", "hidden", "image", "file"}
    if (tag.attrs.get("contenteditable") or "").lower() in {"", "true", "plaintext-only"}:
        return True
    return False


def _is_clickable(tag) -> bool:
    if not tag or not getattr(tag, "name", None):
        return False
    if tag.name in {"a", "button", "summary", "label", "option"}:
        return True
    if tag.name == "input":
        input_type = (tag.attrs.get("type") or "").lower()
        return input_type in {"button", "submit", "radio", "checkbox", "image"}
    role = (tag.attrs.get("role") or "").lower()
    if role in {"button", "link", "menuitem", "tab", "checkbox", "radio"}:
        return True
    if tag.attrs.get("onclick") is not None:
        return True
    return False


def _collect_dom_candidates(html: str):
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    candidates = []
    for tag in soup.find_all(True):
        name = getattr(tag, "name", None)
        if name in {"script", "style", "meta", "link"}:
            continue
        text = _normalize_dom_text(tag.get_text(" ", strip=True))
        attrs = _candidate_attr_texts(tag)
        if not text and not attrs:
            continue
        candidates.append(
            {
                "tag": tag,
                "text": text,
                "attrs": attrs,
                "clickable": _is_clickable(tag),
                "typable": _is_typable(tag),
            }
        )
    return candidates


def _match_dom_candidate(desc: str, action_type: str, candidates):
    norm_desc = _normalize_dom_text(desc or "")
    if not norm_desc or not candidates:
        return None
    best = None
    for cand in candidates:
        if action_type == "type" and not cand["typable"]:
            continue
        if action_type == "click" and not cand["clickable"]:
            continue
        if cand["text"] == norm_desc or norm_desc in cand["attrs"]:
            return cand["tag"]
        if best is None:
            if cand["text"] and norm_desc in cand["text"]:
                best = cand["tag"]
            elif any(norm_desc in attr for attr in cand["attrs"]):
                best = cand["tag"]
    return best


def build_dom_candidates(html: str):
    return _collect_dom_candidates(html)


def resolve_selector_from_candidates(desc: str, action_type: str, candidates) -> tuple[str, Optional[str]]:
    tag = _match_dom_candidate(desc, action_type, candidates)
    if tag is None:
        return "", None
    selector = build_selector(tag)
    xpath = _build_xpath(tag) or None
    return selector, xpath

def extract_interactions_ax(
    ax_nodes: Optional[List[dict]],
    html: Optional[str] = None,
    max_candidates: int = 200,
) -> List["Interaction"]:
    """
    Build interactions directly from AX nodes (for ScriptEnv). Only set ax_id when present.
    """
    if not ax_nodes:
        return []
    interactions: List[Interaction] = []
    dom_candidates = _collect_dom_candidates(html or "") if html else []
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
            selector = ""
            xpath = None
            if dom_candidates:
                selector, xpath = resolve_selector_from_candidates(desc, "click", dom_candidates)
            interactions.append(
                Interaction(
                    action_type="click",
                    selector=selector,
                    xpath=xpath,
                    description=desc,
                    target_url=target_url,
                    text_hint=None,
                    ax_id=str(ax_id),
                    score=1.0 + min(len(desc.split()), 6) * 0.5,
                )
            )
        if role in type_roles:
            desc = name or role or f"field-{ax_id}"
            selector = ""
            xpath = None
            if dom_candidates:
                selector, xpath = resolve_selector_from_candidates(desc, "type", dom_candidates)
            interactions.append(
                Interaction(
                    action_type="type",
                    selector=selector,
                    xpath=xpath,
                    description=desc,
                    target_url=None,
                    text_hint=None,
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
    xpath: Optional[str] = None
    target_url: Optional[str] = None
    text_hint: Optional[str] = None
    ax_id: Optional[str] = None
    score: float = 0.0
