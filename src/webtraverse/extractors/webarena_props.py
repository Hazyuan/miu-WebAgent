from __future__ import annotations

from typing import Dict, List
from urllib.parse import urljoin

from ..core import normalize_text
from .elements import Interaction


CLICKABLE_ROLES = {"button", "link", "menuitem", "tab", "checkbox", "radio"}
TEXT_ROLES = {"textfield", "textbox", "searchbox", "textarea", "combobox", "spinbutton"}


def extract_webarena_actions(
    extra_props: Dict[str, dict],
    base_url: str,
) -> List[Interaction]:
    """
    Build Interaction list from BrowserGym extra_element_properties (bid keyed).
    """
    interactions: List[Interaction] = []
    for bid, props in extra_props.items():
        role = str(props.get("role", "")).lower()
        tag = str(props.get("tag", "")).lower()
        text = normalize_text(props.get("text") or props.get("name") or "")
        href = props.get("href")
        target_url = urljoin(base_url, href) if href else None
        # clickables
        clickable = props.get("clickable") or role in CLICKABLE_ROLES or tag in {"a", "button"}
        if clickable:
            interactions.append(
                Interaction(
                    action_type="click",
                    selector=f"bid[{bid}]",
                    description=text or f"bid-{bid}",
                    target_url=target_url,
                    ax_id=str(bid),
                    score=1.0,
                )
            )
        # text inputs
        input_type = str(props.get("type") or props.get("input_type") or "").lower()
        is_text_input = role in TEXT_ROLES or (tag == "input" and input_type in {"text", "search", "email", "url", "password"})
        if is_text_input:
            interactions.append(
                Interaction(
                    action_type="type",
                    selector=f"bid[{bid}]",
                    description=text or f"bid-{bid}",
                    text_hint=text or "",
                    ax_id=str(bid),
                    score=1.0,
                )
            )
    return interactions
