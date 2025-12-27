from __future__ import annotations

import importlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..agents.synthesis import CompositePlanSynthesizer, CompositeThoughtSynthesizer
from ..prompts import PromptManager
from ..io.task_synthesis_loader import load_graph, load_node_library, sample_composite_paths, iter_atomic_edges
from ..llm.usage import collect_usage
from ..llm.client import LLMClient

logger = logging.getLogger(__name__)


def _import_from_path(path: str):
    mod_path, _, cls_name = path.rpartition(".")
    if not mod_path:
        raise ValueError(f"Invalid class path: {path}")
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


def _build_prompt_manager(prompts_cfg: Dict[str, Any], pm_shared: Optional[PromptManager]) -> Optional[PromptManager]:
    if prompts_cfg:
        try:
            return PromptManager.from_root(
                root=Path(prompts_cfg.get("prompts_dir") or "src/webtraverse/prompts/templates").parent.parent,
                overrides_path=Path(prompts_cfg.get("prompt_overrides")) if prompts_cfg.get("prompt_overrides") else None,
                site=prompts_cfg.get("prompt_site"),
            )
        except Exception as exc:
            logger.warning("Failed to build prompt manager for task_synthesis: %s", exc)
    return pm_shared


def _normalize_domain(domain: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (domain or "").lower())


def _load_role_config(role_path: Optional[str], domain: str) -> Dict[str, Any]:
    if not role_path:
        return {}
    try:
        payload = json.loads(Path(role_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return {}
        if domain and domain in payload:
            return payload.get(domain) or {}
        norm = _normalize_domain(domain)
        if norm in payload:
            return payload.get(norm) or {}
        for key, value in payload.items():
            if _normalize_domain(key) == norm:
                return value or {}
        return payload.get("default") or {}
    except Exception as exc:
        logger.warning("Failed to load role config %s: %s", role_path, exc)
    return {}


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def _load_sft_templates(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    tpl_path = Path(path)
    if not tpl_path.exists():
        return None
    try:
        payload = json.loads(tpl_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load sft templates %s: %s", tpl_path, exc)
        return None
    if not isinstance(payload, dict):
        return None
    if not payload.get("user_templates") or not payload.get("assistant_templates"):
        return None
    return payload


def _template_requires_plan(user_template: str) -> bool:
    template = user_template or ""
    return "<global_plan>" in template and "<current_plan>" in template


def _render_sharegpt_sample(
    templates: Dict[str, Any],
    template_name: str,
    role: str,
    objective: str,
    url: str,
    observation: str,
    previous_action: str,
    global_plan: str,
    current_plan: str,
    reasoning: str,
    action_str: str,
) -> Optional[Dict[str, Any]]:
    user_tpl = (templates.get("user_templates") or {}).get(template_name)
    if not user_tpl:
        return None
    requires_plan = _template_requires_plan(user_tpl)
    assistant_key = "assistant_template_plan" if requires_plan else "assistant_template"
    assistant_tpl = (templates.get("assistant_templates") or {}).get(assistant_key)
    if not assistant_tpl:
        return None
    user_text = user_tpl.format(
        role=role or "",
        objective=objective or "",
        url=url or "",
        observation=observation or "",
        previous_action=previous_action or "None",
    )
    assistant_text = assistant_tpl.format(
        global_plan=global_plan or "",
        current_plan=current_plan or "",
        reasoning=reasoning or "",
        action=action_str or "",
    )
    system_prompt = templates.get("system_prompt") or ""
    return {
        "conversations": [
            {"from": "system", "value": system_prompt},
            {"from": "user", "value": user_text},
            {"from": "gpt", "value": assistant_text},
        ]
    }


def _pick_role(role_cfg: Dict[str, Any], plan_role: Optional[str]) -> str:
    candidates = role_cfg.get("role_candidates") or role_cfg.get("roles") or []
    candidate_names: List[str] = []
    if isinstance(candidates, list) and candidates:
        for entry in candidates:
            if isinstance(entry, dict):
                name = (entry.get("name") or entry.get("role") or "").strip()
            else:
                name = str(entry).strip() if entry is not None else ""
            if name:
                candidate_names.append(name)
    candidate_lookup = {name.lower(): name for name in candidate_names}
    role = (plan_role or "").strip()
    if role and role.lower() in candidate_lookup:
        return candidate_lookup[role.lower()]
    if candidate_names:
        return candidate_names[0]
    fallback = (role_cfg.get("default_role") or "").strip()
    return fallback or "General User"


def _pick_text(*values: Optional[str], default: str = "") -> str:
    for val in values:
        if isinstance(val, str) and val.strip():
            return val.strip()
    for val in values:
        if val:
            return str(val)
    return default


def _truncate_obs(obs: str, limit: int) -> str:
    if not obs:
        return ""
    if limit and limit > 0:
        return obs[:limit]
    return obs


def _action_to_string(action: Dict[str, Any]) -> str:
    action_type = (action.get("action_type") or action.get("type") or "").lower()
    ax_id = action.get("ax_id_parent") or action.get("ax_id") or action.get("element_id") or action.get("id") or ""
    selector = action.get("selector") or ""
    target_url = action.get("target_url") or ""
    text_hint = action.get("text_hint") or ""
    template = action.get("action_template_parent") or action.get("action_template") or ""
    action_desc = action.get("action_desc_parent") or action.get("action_desc") or ""

    def _extract_fill_text(tpl: str) -> str:
        if "fill(" in tpl and "'" in tpl:
            parts = tpl.split("fill(", 1)[-1].strip(")")
            segs = parts.split("','")
            if len(segs) >= 2:
                return segs[1].strip("'").strip("\"")
        return ""

    element_id = ax_id or selector or ""
    if not action_type:
        for key in ("click", "type", "hover", "press", "scroll", "goto", "go_back", "go_forward", "stop"):
            if key in action:
                action_type = key
                if key in ("click", "hover"):
                    element_id = action.get(key) or element_id
                break
    if action_type == "click":
        target = action.get("click") or element_id or action_desc or "target"
        return f"click [{target}]"
    if action_type == "type":
        if not text_hint:
            text_hint = action.get("content") or action.get("text") or _extract_fill_text(template) or ""
        press_enter_after = action.get("press_enter_after", 1)
        target = action.get("id") or element_id or action_desc or "target"
        return f"type [{target}] [{text_hint}] [{press_enter_after}]"
    if action_type == "hover":
        target = action.get("hover") or element_id or action_desc or "target"
        return f"hover [{target}]"
    if action_type == "press":
        key = action.get("key_comb") or action.get("press") or action_desc or ""
        return f"press [{key}]"
    if action_type == "scroll":
        direction = action.get("direction") or action.get("scroll") or "down"
        return f"scroll [{direction}]"
    if action_type in ("navigate", "goto"):
        target = action.get("url") or target_url or action_desc or ""
        return f"goto [{target}]"
    if action_type == "go_back":
        return "go_back"
    if action_type == "go_forward":
        return "go_forward"
    if action_type == "stop":
        answer = action.get("answer") or action_desc or ""
        return f"stop [{answer}]"
    if template:
        return template
    return action_desc or "click [target]"


_PUA_RE = re.compile(r"[\uE000-\uF8FF]")
_ESCAPED_UNICODE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")
_ACTION_LIKE_RE = re.compile(r"^(click|type|hover|press|scroll|goto|go_back|go_forward|stop)\s*\[", re.IGNORECASE)
_ACTION_WRAP_RE = re.compile(r"```(.*?)```", re.DOTALL)
_TYPE_STR_RE = re.compile(r"^type\s*\[(.*?)\]\s*\[(.*?)\](?:\s*\[(.*?)\])?\s*$", re.IGNORECASE)
_ACTION_STR_RE = re.compile(r"^(click|hover|press|scroll|goto|stop)\s*\[(.*?)\]\s*$", re.IGNORECASE)
_OBS_LINE_RE = re.compile(r"^\[(\d+)\]\s+([A-Za-z]+)\s+")
_LABEL_RE = re.compile(r"['\"]([^'\"]+)['\"]")
_INPUT_ROLES = {"textbox", "searchbox", "combobox", "spinbutton", "textarea"}


def _action_type_from_action(action: Dict[str, Any]) -> str:
    return (action.get("action_type") or action.get("type") or "").lower()


def _sample_atomic_payloads(
    nodes: Dict[int, Any],
    edges: List[Dict[str, Any]],
    limit: Optional[int],
    prefer_action_types: List[str],
    scan_limit: Optional[int],
) -> List[Dict[str, Any]]:
    prefer_set = {t.lower() for t in (prefer_action_types or []) if isinstance(t, str)}
    if not prefer_set:
        return list(iter_atomic_edges(nodes, edges, limit=limit))
    preferred: Dict[str, Dict[str, Any]] = {}
    selected: List[Dict[str, Any]] = []
    scanned = 0
    for payload in iter_atomic_edges(nodes, edges):
        scanned += 1
        action_type = _action_type_from_action(payload.get("action") or {})
        if action_type in prefer_set and action_type not in preferred:
            preferred[action_type] = payload
        else:
            selected.append(payload)
        if limit and len(preferred) + len(selected) >= limit and len(preferred) == len(prefer_set):
            break
        if scan_limit and scanned >= scan_limit and limit and len(preferred) + len(selected) >= limit:
            break
    combined = list(preferred.values()) + selected
    if limit:
        combined = combined[:limit]
    return combined


def _score_path_for_action_types(path_payload: Dict[str, Any], prefer_set: set[str]) -> int:
    if not prefer_set:
        return 0
    nodes = path_payload.get("nodes") or []
    score = 0
    for idx in range(1, len(nodes)):
        child = nodes[idx]
        action_type = (getattr(child, "metadata", {}) or {}).get("action_type") or ""
        if str(action_type).lower() in prefer_set:
            score += 1
    return score


def _extract_label_from_obs_line(line: str) -> str:
    match = _LABEL_RE.search(line)
    if match:
        return (match.group(1) or "").strip()
    return ""


def _history_from_action(action: Dict[str, Any]) -> str:
    action_str = _action_to_string(action or {})
    desc = _clean_action_desc(action.get("action_desc_parent") or action.get("action_desc") or "")
    if desc:
        return f"{action_str} | text={desc}"
    return action_str


def _history_from_meta(meta: Optional[Dict[str, Any]]) -> str:
    if not meta:
        return ""
    action = {
        "action_template_parent": meta.get("action_template_parent") or meta.get("action_template") or "",
        "action_desc_parent": meta.get("action_desc_parent") or meta.get("action_desc") or "",
        "action_template": meta.get("action_template_parent") or meta.get("action_template") or "",
        "action_desc": meta.get("action_desc_parent") or meta.get("action_desc") or "",
    }
    return _history_from_action(action)


def _sanitize_action_value(value: str, max_len: int = 160) -> str:
    cleaned = _sanitize_type_value(value)
    if max_len and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _scroll_objective_from_lines(lines: List[str]) -> str:
    for line in lines:
        label = _extract_label_from_obs_line(line)
        if label:
            return f"Scroll down to find {label}"
    return "Scroll down to find information below"


def _sample_stop_payloads(
    nodes: Dict[int, Any],
    limit: Optional[int],
    qa_per_node: int,
) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    per_node = max(1, int(qa_per_node or 1))
    for node_id in sorted(nodes.keys()):
        node = nodes[node_id]
        meta = getattr(node, "metadata", {}) or {}
        pairs = _extract_page_qa(meta)
        if not pairs:
            continue
        for pair in pairs[:per_node]:
            question = pair["q"]
            answer = _sanitize_action_value(pair["a"])
            if not question or not answer:
                continue
            action_template = f"stop [{answer}]"
            action = {
                "action_type": "stop",
                "answer": answer,
                "action_template_parent": action_template,
                "action_template": action_template,
            }
            payloads.append(
                {
                    "parent": node,
                    "child": node,
                    "action": action,
                    "objective": question,
                    "meta": {"qa_question": question, "qa_answer": answer},
                }
            )
            if limit and len(payloads) >= limit:
                return payloads
    return payloads


def _sample_type_payloads(
    nodes: Dict[int, Any],
    limit: Optional[int],
    per_node_limit: int,
    value_mode: str,
    value_model: str,
    value_client: Optional[LLMClient],
    context_lines: int,
    press_enter_default: str,
) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    per_node = max(1, int(per_node_limit or 1))
    ctx_lines = max(0, int(context_lines or 0))
    for node_id in sorted(nodes.keys()):
        node = nodes[node_id]
        obs = node.ax_tree_text or node.html or ""
        if not obs:
            continue
        lines = obs.splitlines()
        candidates = _extract_input_candidates(obs)
        if not candidates:
            continue
        for cand in candidates[:per_node]:
            label = cand.get("label") or ""
            role = cand.get("role") or ""
            ax_id = cand.get("ax_id") or ""
            if not ax_id:
                continue
            value = ""
            if value_mode == "llm":
                line_idx = int(cand.get("line_index", 0) or 0)
                if ctx_lines > 0:
                    start = max(0, line_idx - ctx_lines)
                    end = min(len(lines), line_idx + ctx_lines + 1)
                    context = "\n".join(lines[start:end])
                else:
                    context = "\n".join(lines[:120])
                value = _generate_type_value_llm(
                    url=node.url,
                    field_label=label,
                    field_role=role,
                    context=context,
                    model=value_model,
                    llm_client=value_client,
                )
            if not value:
                value = _heuristic_type_value(label, role)
            value = _sanitize_action_value(value, max_len=80)
            if not value:
                continue
            press_enter = "1" if role == "searchbox" else press_enter_default
            action_template = f"type [{ax_id}] [{value}] [{press_enter}]"
            action = {
                "action_type": "type",
                "action_template_parent": action_template,
                "action_template": action_template,
                "ax_id_parent": ax_id,
                "ax_id": ax_id,
                "text_hint": value,
                "press_enter_after": press_enter,
                "action_desc_parent": label,
                "action_desc": label,
            }
            objective = f"Enter \"{value}\" into \"{label}\"" if label else "Enter text into the field"
            payloads.append(
                {
                    "parent": node,
                    "child": node,
                    "action": action,
                    "objective": objective,
                    "meta": {
                        "field_id": ax_id,
                        "field_role": role,
                        "field_label": label,
                        "field_value": value,
                    },
                }
            )
            if limit and len(payloads) >= limit:
                return payloads
    return payloads


def _sample_scroll_payloads(
    nodes: Dict[int, Any],
    limit: Optional[int],
    min_lines: int,
    head_lines: int,
    tail_lines: int,
    direction: str,
) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    min_lines = max(1, int(min_lines or 0))
    head_lines = max(0, int(head_lines or 0))
    tail_lines = max(0, int(tail_lines or 0))
    scroll_dir = (direction or "down").strip() or "down"
    for node_id in sorted(nodes.keys()):
        node = nodes[node_id]
        obs = node.ax_tree_text or node.html or ""
        if not obs:
            continue
        lines = obs.splitlines()
        if min_lines and len(lines) < min_lines:
            continue
        top = "\n".join(lines[:head_lines]) if head_lines else ""
        bottom_lines = lines[-tail_lines:] if tail_lines else []
        bottom = "\n".join(bottom_lines)
        if not bottom or bottom == top:
            continue
        action_template = f"scroll [{scroll_dir}]"
        action = {
            "action_type": "scroll",
            "direction": scroll_dir,
            "action_template_parent": action_template,
            "action_template": action_template,
        }
        objective = _scroll_objective_from_lines(bottom_lines)
        payloads.append(
            {
                "parent": node,
                "child": node,
                "action": action,
                "objective": objective,
                "meta": {
                    "observation_top": top,
                    "observation_bottom": bottom,
                    "obs_head_lines": head_lines,
                    "obs_tail_lines": tail_lines,
                },
            }
        )
        if limit and len(payloads) >= limit:
            return payloads
    return payloads


def _extract_input_candidates(obs: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    if not obs:
        return candidates
    for idx, line in enumerate(obs.splitlines()):
        normalized = line.replace("\\t", "\t").strip()
        match = _OBS_LINE_RE.match(normalized)
        if not match:
            continue
        ax_id, role = match.group(1), match.group(2).lower()
        if role not in _INPUT_ROLES:
            continue
        label = _extract_label_from_obs_line(normalized)
        candidates.append(
            {
                "ax_id": ax_id,
                "role": role,
                "label": label,
                "line": normalized,
                "line_index": idx,
            }
        )
    return candidates


def _coerce_qa_list(payload: Any) -> List[Dict[str, str]]:
    if not payload:
        return []
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return []
    if isinstance(payload, dict):
        if payload.get("qa") is not None:
            payload = payload.get("qa")
        elif payload.get("page_qa") is not None:
            payload = payload.get("page_qa")
    if not isinstance(payload, list):
        return []
    pairs: List[Dict[str, str]] = []
    for item in payload:
        q = a = ""
        if isinstance(item, dict):
            q = item.get("q") or item.get("question") or ""
            a = item.get("a") or item.get("answer") or ""
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            q, a = item[0], item[1]
        if not q or not a:
            continue
        pairs.append({"q": str(q).strip(), "a": str(a).strip()})
    return pairs


def _extract_page_qa(meta: Dict[str, Any]) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source in ("page_tasks", "page_qa", "qa"):
        payload = meta.get(source)
        if source == "page_tasks" and isinstance(payload, dict):
            payload = payload.get("page_qa") or payload.get("qa")
        for pair in _coerce_qa_list(payload):
            key = (pair["q"].lower(), pair["a"].lower())
            if key in seen:
                continue
            seen.add(key)
            pairs.append(pair)
    return pairs


def _heuristic_type_value(label: str, role: str) -> str:
    norm = (label or "").lower()
    if "email" in norm:
        return "user@example.com"
    if "phone" in norm or "mobile" in norm:
        return "555-0100"
    if "name" in norm:
        return "Alex Chen"
    if "search" in norm or "keyword" in norm or "query" in norm:
        return "order status"
    if "sku" in norm:
        return "SKU-1001"
    if "price" in norm or "amount" in norm:
        return "99.99"
    if "qty" in norm or "quantity" in norm:
        return "2"
    if "date" in norm:
        return "2025-01-15"
    if "zip" in norm or "postal" in norm:
        return "12345"
    if "city" in norm:
        return "New York"
    if "state" in norm:
        return "CA"
    if "country" in norm:
        return "United States"
    if role in {"searchbox", "textbox"}:
        return "test"
    return "sample"


def _sanitize_type_value(value: str) -> str:
    text = (value or "").strip().replace("\n", " ")
    text = text.replace("[", "(").replace("]", ")").replace("```", "")
    return " ".join(text.split())


def _clean_action_desc(text: str) -> str:
    cleaned = _ESCAPED_UNICODE_RE.sub("", text or "")
    cleaned = _PUA_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned


def _normalize_plan_text(text: str) -> str:
    cleaned = _ESCAPED_UNICODE_RE.sub("", text or "")
    cleaned = _PUA_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned


def _is_low_quality_plan(text: str) -> bool:
    if not text:
        return True
    if _ACTION_LIKE_RE.match(text):
        return True
    if text.lower() in {"click", "type", "hover", "press", "scroll", "goto", "go_back", "go_forward", "stop"}:
        return True
    if not re.search(r"[A-Za-z]", text):
        return True
    return False


def _pick_plan_text(text: Optional[str], fallback: str) -> str:
    cleaned = _normalize_plan_text(text or "")
    if _is_low_quality_plan(cleaned):
        return _normalize_plan_text(fallback or "")
    return cleaned


def _fallback_task_from_trace(trace_summary: str, final_hint: str) -> str:
    hint = _normalize_plan_text(final_hint or "")
    if hint:
        return f"Reach the target state: {hint}"
    trace = _normalize_plan_text(trace_summary.replace("\n", " ") if trace_summary else "")
    if trace:
        return "Follow the navigation trace to reach the final page"
    return "Complete the task"


def _extract_numeric_id(text: str) -> Optional[str]:
    m = re.search(r"\[(\d+)\]", text or "")
    return m.group(1) if m else None


def _action_id_in_obs(obs: str, ax_id: Optional[str]) -> bool:
    if not obs or not ax_id:
        return False
    return f"[{ax_id}]" in obs


def _first_id_in_obs(obs: str) -> Optional[str]:
    m = re.search(r"\[(\d+)\]", obs or "")
    return m.group(1) if m else None


def _needs_action_repair(action: Dict[str, Any], obs: str) -> bool:
    action_type = (action.get("action_type") or action.get("type") or "").lower()
    if action_type not in {"click", "type", "hover"}:
        return False
    ax_id = action.get("ax_id_parent") or action.get("ax_id") or _extract_numeric_id(
        action.get("action_template_parent") or action.get("action_template") or ""
    )
    if not ax_id or not str(ax_id).isdigit():
        return True
    return not _action_id_in_obs(obs, str(ax_id))


def _parse_action_string(action_str: str) -> Optional[Dict[str, Any]]:
    text = (action_str or "").strip()
    if not text:
        return None
    lower = text.lower()
    if lower in {"go_back", "go_forward"}:
        return {"action_type": lower, "action_template": lower}
    if lower.startswith("scroll"):
        m = _ACTION_STR_RE.match(text)
        if not m:
            return None
        return {"action_type": "scroll", "action_template": text, "direction": m.group(2)}
    if lower.startswith("type"):
        m = _TYPE_STR_RE.match(text)
        if not m:
            return None
        ax_id = m.group(1).strip()
        content = m.group(2).strip()
        press = m.group(3).strip() if m.group(3) else "1"
        return {
            "action_type": "type",
            "action_template": text,
            "ax_id": ax_id,
            "text_hint": content,
            "press_enter_after": press,
        }
    m = _ACTION_STR_RE.match(text)
    if m:
        action_type = m.group(1).lower()
        target = m.group(2).strip()
        payload = {"action_type": action_type, "action_template": text}
        if action_type in {"click", "hover"}:
            payload["ax_id"] = target
        if action_type == "goto":
            payload["target_url"] = target
        if action_type == "stop":
            payload["answer"] = target
        if action_type == "press":
            payload["key_comb"] = target
        return payload
    return None


def _fallback_action_from_obs(obs: str, prefer_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if not obs:
        return None
    candidates = {
        "click": [],
        "type": [],
    }
    for line in obs.splitlines():
        normalized = line.replace("\\t", "\t")
        m = _OBS_LINE_RE.match(normalized.strip())
        if not m:
            continue
        ax_id, role = m.group(1), m.group(2).lower()
        if role in {"textbox", "searchbox"}:
            candidates["type"].append(ax_id)
        if role in {"link", "button", "menuitem", "tab"}:
            candidates["click"].append(ax_id)
    if prefer_type == "type" and candidates["type"]:
        ax_id = candidates["type"][0]
        return {
            "action_type": "type",
            "action_template": f"type [{ax_id}] [text] [1]",
            "ax_id": ax_id,
            "text_hint": "text",
            "press_enter_after": "1",
        }
    if candidates["click"]:
        ax_id = candidates["click"][0]
        return {"action_type": "click", "action_template": f"click [{ax_id}]", "ax_id": ax_id}
    if candidates["type"]:
        ax_id = candidates["type"][0]
        return {
            "action_type": "type",
            "action_template": f"type [{ax_id}] [text] [1]",
            "ax_id": ax_id,
            "text_hint": "text",
            "press_enter_after": "1",
        }
    return None


def _repair_action_with_llm(
    obs: str,
    url: str,
    action_str: str,
    action_desc: str,
    model: str,
    llm_client: Optional[LLMClient] = None,
) -> Optional[str]:
    if not model:
        return None
    client = llm_client or LLMClient(model=model)
    system = (
        "You are a strict action repairer. The proposed action is invalid because its element id is not present "
        "in the observation. Choose ONE valid action using numeric element ids from the observation that best "
        "matches the intended target (if provided). Return JSON only: "
        "{\"repair\": \"the next action I will perform is ```<action>```\"}."
    )
    intended = _normalize_plan_text(action_desc or "")
    user = (
        f"URL:\\n{url}\\n\\n"
        f"OBSERVATION:\\n{obs}\\n\\n"
        f"INTENDED TARGET:\\n{intended or '(none)'}\\n\\n"
        f"PROPOSED ACTION:\\n{action_str}\\n"
    )
    raw = client.chat(
        [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ],
        response_format={"type": "json_object"},
        caller="ActionRepair",
    )
    try:
        payload = json.loads(raw or "{}")
    except Exception:
        return None
    repair = payload.get("repair") or payload.get("action") or ""
    match = _ACTION_WRAP_RE.search(repair)
    if match:
        return match.group(1).strip()
    if isinstance(repair, str) and repair.strip():
        return repair.strip()
    return None


def _generate_type_value_llm(
    url: str,
    field_label: str,
    field_role: str,
    context: str,
    model: str,
    llm_client: Optional[LLMClient] = None,
) -> str:
    if not model:
        return ""
    client = llm_client or LLMClient(model=model)
    system = (
        "You generate a short, realistic input value for a web form field. "
        "Return JSON only: {\"value\": \"...\", \"press_enter_after\": 0/1}."
    )
    user = (
        f"URL:\n{url}\n\n"
        f"FIELD LABEL:\n{field_label or '(none)'}\n\n"
        f"FIELD ROLE:\n{field_role or '(none)'}\n\n"
        f"CONTEXT:\n{context or '(none)'}\n"
    )
    raw = client.chat(
        [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]},
        ],
        response_format={"type": "json_object"},
        caller="TypeValue",
    )
    try:
        payload = json.loads(raw or "{}")
    except Exception:
        return ""
    value = payload.get("value") or ""
    return _sanitize_type_value(str(value))


def _maybe_repair_action(
    action: Dict[str, Any],
    obs: str,
    url: str,
    model: str,
    llm_client: Optional[LLMClient] = None,
    max_attempts: int = 2,
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    if not _needs_action_repair(action, obs):
        return action
    proposed = _action_to_string(action)
    action_desc = action.get("action_desc_parent") or action.get("action_desc") or ""
    updated = dict(action)
    attempts = max(1, int(max_attempts))
    for _ in range(attempts):
        repaired = _repair_action_with_llm(
            obs,
            url,
            proposed,
            action_desc,
            model,
            llm_client=llm_client,
        )
        if not repaired:
            continue
        parsed = _parse_action_string(repaired)
        if not parsed:
            continue
        updated["action_template_parent"] = repaired
        updated["action_template"] = repaired
        updated["action_type"] = parsed.get("action_type")
        if "ax_id" in parsed:
            updated["ax_id_parent"] = parsed.get("ax_id")
            updated["ax_id"] = parsed.get("ax_id")
        if parsed.get("action_type") == "type":
            updated["text_hint"] = parsed.get("text_hint", "")
            updated["press_enter_after"] = parsed.get("press_enter_after", "1")
        if parsed.get("action_type") == "goto":
            updated["target_url"] = parsed.get("target_url")
        else:
            updated["target_url"] = None
        updated["action_desc_parent"] = ""
        updated["action_desc"] = ""
        if not _needs_action_repair(updated, obs):
            return updated
    if allow_fallback:
        prefer_type = (action.get("action_type") or "").lower()
        fallback = _fallback_action_from_obs(obs, prefer_type=prefer_type)
        if fallback:
            updated["action_template_parent"] = fallback.get("action_template")
            updated["action_template"] = fallback.get("action_template")
            updated["action_type"] = fallback.get("action_type")
            if "ax_id" in fallback:
                updated["ax_id_parent"] = fallback.get("ax_id")
                updated["ax_id"] = fallback.get("ax_id")
            if fallback.get("action_type") == "type":
                updated["text_hint"] = fallback.get("text_hint", "text")
                updated["press_enter_after"] = fallback.get("press_enter_after", "1")
            updated["target_url"] = None
            updated["action_desc_parent"] = ""
            updated["action_desc"] = ""
    if allow_fallback and _needs_action_repair(updated, obs):
        forced = _first_id_in_obs(obs)
        if forced:
            updated["action_type"] = "click"
            updated["action_template_parent"] = f"click [{forced}]"
            updated["action_template"] = f"click [{forced}]"
            updated["ax_id_parent"] = forced
            updated["ax_id"] = forced
            updated["target_url"] = None
            updated["action_desc_parent"] = ""
            updated["action_desc"] = ""
    return updated


def _ensure_plan_intent(global_plan: str, role: Optional[str], task: Optional[str]) -> str:
    plan = _normalize_plan_text(global_plan or "")
    role_clean = _normalize_plan_text(role or "")
    task_clean = _normalize_plan_text(task or "")
    if not role_clean or not task_clean:
        return plan or task_clean or role_clean
    if role_clean.lower() in plan.lower() and task_clean.lower() in plan.lower():
        return plan
    prefix = f"As a {role_clean}, the user intends to {task_clean}."
    if plan:
        return f"{prefix} {plan}"
    return prefix


def _extract_plan_pool(plan_ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_pool: Any = plan_ctx.get("plan_pool")
    if isinstance(raw_pool, str):
        try:
            parsed = json.loads(raw_pool)
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("plan_pool"), list):
            raw_pool = parsed.get("plan_pool")
        elif isinstance(parsed, list):
            raw_pool = parsed
    if not isinstance(raw_pool, list) or not raw_pool:
        return [plan_ctx]
    pool: List[Dict[str, Any]] = []
    for item in raw_pool:
        if not isinstance(item, dict):
            continue
        candidate = dict(item)
        if not candidate.get("task"):
            candidate["task"] = plan_ctx.get("task") or ""
        if not candidate.get("role"):
            candidate["role"] = plan_ctx.get("role") or ""
        if not candidate.get("persona") and plan_ctx.get("persona"):
            candidate["persona"] = plan_ctx.get("persona")
        if candidate.get("global_plan") is None:
            candidate["global_plan"] = plan_ctx.get("global_plan") or ""
        if "is_success" not in candidate:
            candidate["is_success"] = plan_ctx.get("is_success")
        global_plan = candidate.get("global_plan")
        if isinstance(global_plan, list):
            candidate["global_plan"] = "\n".join(str(step) for step in global_plan if step is not None)
        pool.append(candidate)
    return pool or [plan_ctx]


def _derive_objective(action: Dict[str, Any], parent, child) -> str:
    action_type = (action.get("action_type") or action.get("type") or "").lower()
    desc_raw = action.get("action_desc_parent") or action.get("action_desc") or ""
    desc = _clean_action_desc(desc_raw)
    target_url = action.get("target_url") or ""
    ax_id = action.get("ax_id_parent") or action.get("ax_id") or ""
    if action_type == "type":
        if desc:
            return f"Enter input into \"{desc}\""
        return "Enter input into the field"
    if action_type == "click":
        if desc and target_url:
            return f"Open the \"{desc}\" page"
        if desc:
            return f"Click \"{desc}\""
    if target_url:
        return f"Navigate to {target_url}"
    if desc:
        return f"Perform action on \"{desc}\""
    if ax_id:
        return f"Interact with element {ax_id}"
    if child and getattr(child, "url", ""):
        return f"Reach {child.url}"
    return "Execute the next action"


def _usage_snapshot(agent: Any) -> Dict[str, Any]:
    if not agent:
        return {"prompt_tokens": 0, "completion_tokens": 0, "call_count": 0, "estimated_cost": 0.0}
    usage = getattr(getattr(agent, "llm_client", None), "token_usage", None)
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "call_count": int(getattr(usage, "call_count", 0) or 0),
        "estimated_cost": float(getattr(usage, "estimated_cost", 0.0) or 0.0),
    }


def _usage_delta(prev: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt_tokens": current.get("prompt_tokens", 0) - prev.get("prompt_tokens", 0),
        "completion_tokens": current.get("completion_tokens", 0) - prev.get("completion_tokens", 0),
        "call_count": current.get("call_count", 0) - prev.get("call_count", 0),
        "estimated_cost": current.get("estimated_cost", 0.0) - prev.get("estimated_cost", 0.0),
    }


@dataclass
class TaskStep:
    step_index: int
    current_plan: str
    reasoning: str
    observation_summary: str
    low_level_instruction: str
    action: Dict[str, Any]
    action_str: str
    previous_action: str
    observation: str
    url: str
    node_ids: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "current_plan": self.current_plan,
            "reasoning": self.reasoning,
            "observation_summary": self.observation_summary,
            "low_level_instruction": self.low_level_instruction,
            "action": self.action,
            "action_str": self.action_str,
            "previous_action": self.previous_action,
            "observation": self.observation,
            "url": self.url,
            "node_ids": self.node_ids,
        }


@dataclass
class TaskTrajectory:
    record_id: str
    mode: str
    domain: str
    role: str
    task: str
    global_plan: str
    trace_summary: str
    final_hint: str
    node_ids: List[int]
    provenance: Dict[str, Any]
    steps: List[TaskStep] = field(default_factory=list)

    def add_step(self, step: TaskStep) -> None:
        self.steps.append(step)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "mode": self.mode,
            "domain": self.domain,
            "role": self.role,
            "task": self.task,
            "global_plan": self.global_plan,
            "trace_summary": self.trace_summary,
            "final_hint": self.final_hint,
            "node_ids": self.node_ids,
            "provenance": self.provenance,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass
class TaskSynthesisRunner:
    stage_cfg: Dict[str, Any]
    run_root: Path
    pm_shared: Optional[PromptManager]
    graph_path: Path
    node_dir: Path

    def run(self) -> None:
        prompts_cfg = self.stage_cfg.get("prompts") or {}
        sampler_cfg = self.stage_cfg.get("sampler") or {}
        agent_cfg = self.stage_cfg.get("agent_config") or {}
        mode = (sampler_cfg.get("mode") or "composite").lower()
        atomic_mode = None
        if mode == "atomic":
            atomic_mode = "edge"
        elif mode.startswith("atomic_"):
            atomic_mode = mode.split("atomic_", 1)[-1] or "edge"
        is_atomic = atomic_mode is not None
        prompt_manager = _build_prompt_manager(prompts_cfg, self.pm_shared)
        plan_agent = None
        thought_agent = None
        repair_model = agent_cfg.get("repair_model") or agent_cfg.get("model") or ""
        action_repair_enabled = bool(agent_cfg.get("action_repair", True))
        action_repair_max_attempts = int(agent_cfg.get("action_repair_max_attempts", 2))
        action_repair_drop_invalid = bool(agent_cfg.get("action_repair_drop_invalid", False))
        action_repair_fallback = bool(agent_cfg.get("action_repair_fallback", True))
        if agent_cfg.get("dry_run"):
            repair_model = ""
            action_repair_enabled = False
        repair_client: Optional[LLMClient] = None

        def _get_repair_client() -> Optional[LLMClient]:
            nonlocal repair_client
            if not action_repair_enabled or not repair_model:
                return None
            if repair_client is None:
                repair_client = LLMClient(model=repair_model)
            return repair_client
        if not is_atomic:
            plan_cls = self.stage_cfg.get("plan_agent") or "webtraverse.agents.synthesis.planning.CompositePlanSynthesizer"
            thought_cls = self.stage_cfg.get("thought_agent") or "webtraverse.agents.synthesis.planning.CompositeThoughtSynthesizer"
            plan_prompt_name = self.stage_cfg.get("plan_prompt") or "plan_synthesis"
            thought_prompt_name = self.stage_cfg.get("thought_prompt") or "thought_synthesis"
            plan_builder = prompt_manager.get_builder(plan_prompt_name) if prompt_manager else None
            thought_builder = prompt_manager.get_builder(thought_prompt_name) if prompt_manager else None
            plan_agent = _import_from_path(plan_cls)(config=agent_cfg, prompt_builder=plan_builder)
            thought_agent = _import_from_path(thought_cls)(config=agent_cfg, prompt_builder=thought_builder)
        atomic_agent = None
        if is_atomic:
            atomic_cls = self.stage_cfg.get("atomic_agent") or "webtraverse.agents.synthesis.atomic.AtomicSynthesizer"
            atomic_prompt = self.stage_cfg.get("atomic_prompt")
            if not atomic_prompt:
                if atomic_mode in {"scroll"}:
                    atomic_prompt = "atomic_scroll_synthesis"
                elif atomic_mode in {"stop", "qa"}:
                    atomic_prompt = "atomic_stop_synthesis"
                elif atomic_mode in {"type"}:
                    atomic_prompt = "atomic_type_synthesis"
                else:
                    atomic_prompt = "atomic_synthesis"
            atomic_builder = prompt_manager.get_builder(atomic_prompt) if prompt_manager else None
            atomic_agent = _import_from_path(atomic_cls)(config=agent_cfg, prompt_builder=atomic_builder)

        graph = load_graph(self.graph_path)
        nodes = load_node_library(self.node_dir, graph["nodes"])
        if not nodes:
            logger.warning("TaskSynthesisRunner: node library empty at %s", self.node_dir)
            return
        stage_name = self.stage_cfg.get("name") or "task_synthesis"
        stage_dir = self.run_root / stage_name
        domain = agent_cfg.get("domain") or ""
        role_cfg_path = agent_cfg.get("role_config") or agent_cfg.get("vibe_config")
        role_cfg = _load_role_config(role_cfg_path, domain)
        trace_summary_max_steps = int(
            sampler_cfg.get("trace_summary_max_steps")
            or agent_cfg.get("trace_summary_max_steps")
            or 12
        )
        obs_limit = int(agent_cfg.get("axtree_limit") or agent_cfg.get("obs_limit") or 2000)
        sft_templates_path = (
            self.stage_cfg.get("sft_templates")
            or self.stage_cfg.get("sft_templates_path")
            or prompts_cfg.get("sft_templates")
            or prompts_cfg.get("sft_templates_path")
        )
        if not sft_templates_path:
            for candidate in (Path("src/webtraverse/prompts/templates/sft_templates.json"),):
                if candidate.exists():
                    sft_templates_path = str(candidate)
                    break
        sft_templates = _load_sft_templates(sft_templates_path)
        usage_state = {
            "plan_agent": _usage_snapshot(plan_agent),
            "thought_agent": _usage_snapshot(thought_agent),
            "atomic_agent": _usage_snapshot(atomic_agent),
        }
        type_value_mode = (sampler_cfg.get("type_value_mode") or agent_cfg.get("type_value_mode") or "heuristic").lower()
        type_value_model = (
            sampler_cfg.get("type_value_model")
            or agent_cfg.get("type_value_model")
            or agent_cfg.get("model")
            or ""
        )
        type_value_client: Optional[LLMClient] = None
        if agent_cfg.get("dry_run"):
            type_value_mode = "heuristic"

        plan_rows: List[Dict[str, Any]] = []
        step_rows: List[Dict[str, Any]] = []
        trace_rows: List[Dict[str, Any]] = []
        record_rows: List[TaskTrajectory] = []
        sharegpt_outputs: Dict[str, List[Dict[str, Any]]] = {}
        if self.stage_cfg.get("sft_template") or prompts_cfg.get("sft_template"):
            logger.warning("Legacy sft_template is deprecated and ignored; use sft_templates (ShareGPT) only.")

        if is_atomic:
            edge_limit = sampler_cfg.get("edge_limit")
            atomic_payloads: List[Dict[str, Any]] = []
            mode_label = "atomic" if atomic_mode == "edge" else f"atomic_{atomic_mode}"
            if atomic_mode == "edge":
                prefer_action_types = sampler_cfg.get("prefer_action_types") or []
                edge_scan_limit = sampler_cfg.get("edge_scan_limit")
                atomic_payloads = _sample_atomic_payloads(
                    nodes,
                    graph["edges"],
                    limit=edge_limit,
                    prefer_action_types=prefer_action_types,
                    scan_limit=edge_scan_limit,
                )
            elif atomic_mode in {"stop", "qa"}:
                qa_limit = sampler_cfg.get("qa_limit") or sampler_cfg.get("stop_limit") or edge_limit
                qa_per_node = sampler_cfg.get("qa_per_node") or 1
                atomic_payloads = _sample_stop_payloads(
                    nodes,
                    limit=qa_limit,
                    qa_per_node=qa_per_node,
                )
            elif atomic_mode == "type":
                type_limit = sampler_cfg.get("type_limit") or edge_limit
                type_per_node = sampler_cfg.get("type_per_node") or 1
                type_value_mode = (sampler_cfg.get("type_value_mode") or "").lower()
                type_value_model = (
                    sampler_cfg.get("type_value_model")
                    or agent_cfg.get("type_value_model")
                    or agent_cfg.get("model")
                    or ""
                )
                if type_value_mode not in {"llm", "heuristic"}:
                    type_value_mode = "llm" if type_value_model else "heuristic"
                type_context_lines = sampler_cfg.get("type_value_context_lines") or 20
                type_press_enter = str(sampler_cfg.get("type_press_enter_after") or "0")
                type_value_client: Optional[LLMClient] = None

                def _get_type_value_client() -> Optional[LLMClient]:
                    nonlocal type_value_client
                    if type_value_mode != "llm" or not type_value_model:
                        return None
                    if type_value_client is None:
                        type_value_client = LLMClient(model=type_value_model)
                    return type_value_client

                atomic_payloads = _sample_type_payloads(
                    nodes,
                    limit=type_limit,
                    per_node_limit=type_per_node,
                    value_mode=type_value_mode,
                    value_model=type_value_model,
                    value_client=_get_type_value_client(),
                    context_lines=type_context_lines,
                    press_enter_default=type_press_enter,
                )
            elif atomic_mode == "scroll":
                scroll_limit = sampler_cfg.get("scroll_limit") or edge_limit
                scroll_min_lines = sampler_cfg.get("scroll_min_lines") or 160
                scroll_head_lines = sampler_cfg.get("scroll_head_lines") or 50
                scroll_tail_lines = sampler_cfg.get("scroll_tail_lines") or 50
                scroll_direction = sampler_cfg.get("scroll_direction") or "down"
                atomic_payloads = _sample_scroll_payloads(
                    nodes,
                    limit=scroll_limit,
                    min_lines=scroll_min_lines,
                    head_lines=scroll_head_lines,
                    tail_lines=scroll_tail_lines,
                    direction=scroll_direction,
                )
            else:
                logger.warning("Unknown atomic mode '%s'; falling back to edge sampling.", atomic_mode)
                atomic_payloads = _sample_atomic_payloads(
                    nodes,
                    graph["edges"],
                    limit=edge_limit,
                    prefer_action_types=[],
                    scan_limit=None,
                )
            if not atomic_payloads:
                logger.warning("No atomic payloads available for mode '%s'.", atomic_mode)
            for idx, payload in enumerate(atomic_payloads):
                parent = payload["parent"]
                child = payload["child"]
                obs_raw = parent.ax_tree_text or parent.html or ""
                obs = _truncate_obs(obs_raw, obs_limit)
                repaired_action = _maybe_repair_action(
                    payload["action"] or {},
                    obs_raw,
                    parent.url,
                    repair_model,
                    llm_client=_get_repair_client(),
                    max_attempts=action_repair_max_attempts,
                    allow_fallback=action_repair_fallback,
                )
                if repaired_action.get("action_template_parent") != payload["action"].get("action_template_parent"):
                    logger.info(
                        "Atomic action repaired (edge=%s): %s -> %s",
                        idx,
                        payload["action"].get("action_template_parent"),
                        repaired_action.get("action_template_parent"),
                    )
                if action_repair_enabled and _needs_action_repair(repaired_action, obs_raw):
                    if action_repair_drop_invalid:
                        logger.warning(
                            "Atomic action invalid after repair (edge=%s); dropping sample.",
                            idx,
                        )
                        continue
                    logger.warning(
                        "Atomic action invalid after repair (edge=%s); keeping repaired action.",
                        idx,
                    )
                objective = payload.get("objective") or _derive_objective(repaired_action, parent, child)
                meta = {
                    "objective": objective,
                    "url": parent.url,
                    "previous_action": _history_from_meta(parent.metadata if hasattr(parent, "metadata") else {}),
                    "role_config": role_cfg,
                    "domain": domain,
                    "provenance": {"edge_index": idx},
                }
                extra_meta = payload.get("meta") or {}
                if isinstance(extra_meta, dict):
                    meta.update(extra_meta)
                history = []
                atomic_result = atomic_agent.run(obs=obs, action=repaired_action, history=history, metadata=meta) if atomic_agent else {}
                if atomic_agent:
                    current = _usage_snapshot(atomic_agent)
                    delta = _usage_delta(usage_state["atomic_agent"], current)
                    if delta["call_count"]:
                        logger.info(
                            "LLM usage delta (atomic_agent, edge=%s): prompt=%s completion=%s calls=%s est_cost=$%.4f",
                            idx,
                            delta["prompt_tokens"],
                            delta["completion_tokens"],
                            delta["call_count"],
                            delta["estimated_cost"],
                        )
                        usage_state["atomic_agent"] = current
                task_text = _pick_plan_text(atomic_result.get("task"), objective)
                role_text = _pick_role(role_cfg, _pick_text(atomic_result.get("role"), atomic_result.get("persona")))
                current_step_text = _pick_plan_text(
                    _pick_text(atomic_result.get("current_plan"), atomic_result.get("current_plan_step")),
                    objective,
                )
                reasoning_text = _pick_text(atomic_result.get("reasoning"), atomic_result.get("thought"))
                plan_id = f"{mode_label}-{idx}"
                node_ids = [parent.node_id] if parent.node_id == child.node_id else [parent.node_id, child.node_id]
                plan_row = {
                    "plan_id": plan_id,
                    "mode": mode_label,
                    "task": task_text,
                    "role": role_text,
                    "persona": role_text,
                    "global_plan": "",
                    "is_success": atomic_result.get("is_success"),
                    "node_ids": node_ids,
                    "provenance": {"edge_index": idx},
                }
                action_gt = repaired_action or {}
                action_str = _action_to_string(action_gt)
                previous_action = _history_from_meta(parent.metadata if hasattr(parent, "metadata") else {})
                step_row = {
                    "plan_id": plan_id,
                    "step_index": 0,
                    "current_plan_step": current_step_text,
                    "current_plan": current_step_text,
                    "observation_summary": atomic_result.get("observation_summary", ""),
                    "thought": reasoning_text,
                    "reasoning": reasoning_text,
                    "low_level_instruction": atomic_result.get("low_level_instruction", ""),
                    "action": action_gt,
                    "action_str": action_str,
                    "previous_action": previous_action,
                    "observation": obs,
                    "url": parent.url,
                    "node_ids": {"parent": parent.node_id, "child": child.node_id},
                }
                step_rows.append(step_row)
                plan_rows.append(plan_row)
                trace_rows.append({"plan": plan_row, "frame": step_row})
                trajectory = TaskTrajectory(
                    record_id=plan_id,
                    mode=mode_label,
                    domain=domain,
                    role=role_text,
                    task=task_text,
                    global_plan="",
                    trace_summary="",
                    final_hint="",
                    node_ids=node_ids,
                    provenance={"edge_index": idx},
                )
                trajectory.add_step(
                    TaskStep(
                        step_index=0,
                        current_plan=current_step_text,
                        reasoning=reasoning_text,
                        observation_summary=atomic_result.get("observation_summary", ""),
                        low_level_instruction=atomic_result.get("low_level_instruction", ""),
                        action=action_gt,
                        action_str=action_str,
                        previous_action=previous_action,
                        observation=obs,
                        url=parent.url,
                        node_ids={"parent": parent.node_id, "child": child.node_id},
                    )
                )
                record_rows.append(trajectory)
                if sft_templates:
                    for template_name, user_tpl in (sft_templates.get("user_templates") or {}).items():
                        if _template_requires_plan(user_tpl):
                            continue
                        sample = _render_sharegpt_sample(
                            sft_templates,
                            template_name,
                            role_text,
                            task_text,
                            parent.url,
                            obs,
                            previous_action,
                            "",
                            current_step_text,
                            reasoning_text,
                            action_str,
                        )
                        if sample:
                            sharegpt_outputs.setdefault(template_name, []).append(sample)
        else:
            depth_range = tuple(agent_cfg.get("depth_range", (3, 10)))
            traj_limit = sampler_cfg.get("traj_limit") or 50
            history_len = int(agent_cfg.get("history_len", 3) or 0)
            prefer_action_types = sampler_cfg.get("prefer_action_types") or []
            prefer_set = {t.lower() for t in prefer_action_types if isinstance(t, str)}
            if prefer_set:
                pool_limit = int(sampler_cfg.get("traj_pool_limit") or traj_limit * 5)
                pool = list(
                    sample_composite_paths(
                        nodes,
                        graph["edges"],
                        depth_range=depth_range,
                        limit=pool_limit,
                        trace_summary_max_steps=trace_summary_max_steps,
                    )
                )
                pool.sort(key=lambda payload: _score_path_for_action_types(payload, prefer_set), reverse=True)
                paths = pool[:traj_limit]
            else:
                paths = list(
                    sample_composite_paths(
                        nodes,
                        graph["edges"],
                        depth_range=depth_range,
                        limit=traj_limit,
                        trace_summary_max_steps=trace_summary_max_steps,
                    )
                )
            for traj_idx, path_payload in enumerate(paths):
                meta = {
                    "role_config": role_cfg,
                    "domain": domain,
                    "provenance": {"node_ids": path_payload["node_ids"], "traj_index": traj_idx},
                    "final_hint": path_payload.get("final_hint", ""),
                    "plan_pool_size": int(agent_cfg.get("plan_pool_size") or 1),
                }
                plan_ctx = plan_agent.run(trace_summary=path_payload["trace_summary"], metadata=meta) if plan_agent else {}
                fallback_task = _fallback_task_from_trace(
                    path_payload.get("trace_summary", ""),
                    path_payload.get("final_hint", ""),
                )
                plan_ctx["task"] = _pick_plan_text(plan_ctx.get("task"), fallback_task)
                plan_ctx["role"] = _pick_role(role_cfg, _pick_text(plan_ctx.get("role"), plan_ctx.get("persona")))
                plan_ctx["global_plan"] = _pick_plan_text(plan_ctx.get("global_plan"), plan_ctx["task"])
                plan_ctx["global_plan"] = _ensure_plan_intent(
                    plan_ctx.get("global_plan") or "",
                    plan_ctx.get("role"),
                    plan_ctx.get("task"),
                )
                if plan_agent:
                    current = _usage_snapshot(plan_agent)
                    delta = _usage_delta(usage_state["plan_agent"], current)
                    if delta["call_count"]:
                        logger.info(
                            "LLM usage delta (plan_agent, traj=%s): prompt=%s completion=%s calls=%s est_cost=$%.4f",
                            traj_idx,
                            delta["prompt_tokens"],
                            delta["completion_tokens"],
                            delta["call_count"],
                            delta["estimated_cost"],
                        )
                        usage_state["plan_agent"] = current
                plan_pool = _extract_plan_pool(plan_ctx)
                step_payloads: List[Dict[str, Any]] = []
                for step_idx in range(1, len(path_payload["nodes"])):
                    parent = path_payload["nodes"][step_idx - 1]
                    child = path_payload["nodes"][step_idx]
                    action = {
                        "action_template_parent": child.metadata.get("action_template_parent")
                        or child.metadata.get("action_template")
                        or child.metadata.get("action_desc_parent")
                        or child.metadata.get("action_desc")
                        or child.metadata.get("action_type"),
                        "action_desc_parent": child.metadata.get("action_desc_parent") or child.metadata.get("action_desc"),
                        "action_template": child.metadata.get("action_template_parent")
                        or child.metadata.get("action_template")
                        or child.metadata.get("action_desc_parent")
                        or child.metadata.get("action_desc")
                        or child.metadata.get("action_type"),
                        "action_desc": child.metadata.get("action_desc_parent") or child.metadata.get("action_desc"),
                        "action_type": child.metadata.get("action_type"),
                        "selector": child.metadata.get("selector"),
                        "target_url": child.metadata.get("target_url"),
                        "ax_id_parent": child.metadata.get("ax_id_parent") or child.metadata.get("ax_id"),
                        "ax_id": child.metadata.get("ax_id_parent") or child.metadata.get("ax_id"),
                    }
                    obs_raw = parent.ax_tree_text or parent.html or ""
                    obs = _truncate_obs(obs_raw, obs_limit)
                    repaired_action = _maybe_repair_action(
                        action,
                        obs_raw,
                        parent.url,
                        repair_model,
                        llm_client=_get_repair_client(),
                        max_attempts=action_repair_max_attempts,
                        allow_fallback=action_repair_fallback,
                    )
                    if repaired_action.get("action_template_parent") != action.get("action_template_parent"):
                        logger.info(
                            "Composite action repaired (traj=%s step=%s): %s -> %s",
                            traj_idx,
                            step_idx - 1,
                            action.get("action_template_parent"),
                            repaired_action.get("action_template_parent"),
                        )
                    if action_repair_enabled and _needs_action_repair(repaired_action, obs_raw):
                        if action_repair_drop_invalid:
                            logger.warning(
                                "Composite action invalid after repair (traj=%s step=%s); dropping step.",
                                traj_idx,
                                step_idx - 1,
                            )
                            continue
                        logger.warning(
                            "Composite action invalid after repair (traj=%s step=%s); keeping repaired action.",
                            traj_idx,
                            step_idx - 1,
                        )
                    action = repaired_action
                    action_str = _action_to_string(action)
                    step_fallback = _derive_objective(action, parent, child)
                    step_payloads.append(
                        {
                            "step_index": step_idx - 1,
                            "parent": parent,
                            "child": child,
                            "action": action,
                            "action_str": action_str,
                            "observation": obs,
                            "step_fallback": step_fallback,
                        }
                    )
                for variant_idx, variant in enumerate(plan_pool):
                    variant_ctx = dict(plan_ctx)
                    if isinstance(variant, dict):
                        variant_ctx.update(variant)
                    variant_ctx["task"] = _pick_plan_text(variant_ctx.get("task"), fallback_task)
                    variant_ctx["role"] = _pick_role(
                        role_cfg,
                        _pick_text(variant_ctx.get("role"), variant_ctx.get("persona")),
                    )
                    variant_ctx["global_plan"] = _pick_plan_text(variant_ctx.get("global_plan"), variant_ctx["task"])
                    variant_ctx["global_plan"] = _ensure_plan_intent(
                        variant_ctx.get("global_plan") or "",
                        variant_ctx.get("role"),
                        variant_ctx.get("task"),
                    )
                    variant_ctx["persona"] = variant_ctx.get("persona") or variant_ctx.get("role")
                    variant_suffix = f"-v{variant_idx}" if len(plan_pool) > 1 else ""
                    plan_id = f"traj-{traj_idx}{variant_suffix}"
                    plan_row = {
                        "plan_id": plan_id,
                        "mode": "composite",
                        "task": variant_ctx.get("task"),
                        "role": variant_ctx.get("role"),
                        "persona": variant_ctx.get("persona"),
                        "global_plan": variant_ctx.get("global_plan") or "",
                        "is_success": variant_ctx.get("is_success"),
                        "node_ids": path_payload["node_ids"],
                        "provenance": variant_ctx.get("provenance") or plan_ctx.get("provenance") or {},
                    }
                    plan_rows.append(plan_row)
                    trajectory = TaskTrajectory(
                        record_id=plan_id,
                        mode="composite",
                        domain=domain,
                        role=variant_ctx.get("role") or "",
                        task=variant_ctx.get("task") or "",
                        global_plan=variant_ctx.get("global_plan") or "",
                        trace_summary=path_payload.get("trace_summary", ""),
                        final_hint=path_payload.get("final_hint", ""),
                        node_ids=path_payload["node_ids"],
                        provenance=variant_ctx.get("provenance") or plan_ctx.get("provenance") or {},
                    )
                    history = []
                    for payload in step_payloads:
                        parent = payload["parent"]
                        child = payload["child"]
                        obs = payload["observation"]
                        action = payload["action"]
                        actor = thought_agent.run(variant_ctx, obs, action, history=history) if thought_agent else {}
                        if thought_agent:
                            current = _usage_snapshot(thought_agent)
                            delta = _usage_delta(usage_state["thought_agent"], current)
                            if delta["call_count"]:
                                logger.info(
                                    "LLM usage delta (thought_agent, traj=%s step=%s): prompt=%s completion=%s calls=%s est_cost=$%.4f",
                                    traj_idx,
                                    payload["step_index"],
                                    delta["prompt_tokens"],
                                    delta["completion_tokens"],
                                    delta["call_count"],
                                    delta["estimated_cost"],
                                )
                                usage_state["thought_agent"] = current
                        current_step = _pick_plan_text(
                            _pick_text(actor.get("current_plan"), actor.get("current_plan_step")),
                            payload["step_fallback"],
                        )
                        reasoning_text = _pick_text(actor.get("reasoning"), actor.get("thought"))
                        row = {
                            "plan_id": plan_id,
                            "step_index": payload["step_index"],
                            "current_plan_step": current_step,
                            "current_plan": current_step,
                            "observation_summary": actor.get("observation_summary", ""),
                            "thought": reasoning_text,
                            "reasoning": reasoning_text,
                            "low_level_instruction": actor.get("low_level_instruction", ""),
                            "action": action,
                            "action_str": payload["action_str"],
                            "previous_action": _history_from_action(history[-1].get("action") or {}) if history else "",
                            "observation": obs,
                            "url": parent.url,
                            "node_ids": {"parent": parent.node_id, "child": child.node_id},
                        }
                        step_rows.append(row)
                        trace_rows.append({"plan": plan_row, "frame": row})
                        history.append(
                            {
                                "obs": obs,
                                "action": action,
                                "action_str": payload["action_str"],
                                "thought": reasoning_text,
                            }
                        )
                        trajectory.add_step(
                            TaskStep(
                                step_index=row["step_index"],
                                current_plan=current_step,
                                reasoning=reasoning_text,
                                observation_summary=row.get("observation_summary", ""),
                                low_level_instruction=row.get("low_level_instruction", ""),
                                action=action,
                                action_str=payload["action_str"],
                                previous_action=row.get("previous_action", ""),
                                observation=obs,
                                url=parent.url,
                                node_ids={"parent": parent.node_id, "child": child.node_id},
                            )
                        )
                        if sft_templates:
                            for template_name, user_tpl in (sft_templates.get("user_templates") or {}).items():
                                sample = _render_sharegpt_sample(
                                    sft_templates,
                                    template_name,
                                    variant_ctx.get("role") or "",
                                    variant_ctx.get("task") or "",
                                    parent.url,
                                    obs,
                                    row.get("previous_action") or "",
                                    variant_ctx.get("global_plan") or "",
                                    current_step,
                                    reasoning_text,
                                    payload["action_str"],
                                )
                                if sample:
                                    sharegpt_outputs.setdefault(template_name, []).append(sample)
                        if history_len > 0 and len(history) > history_len:
                            history = history[-history_len:]
                    record_rows.append(trajectory)

        _write_jsonl(stage_dir / "plans.jsonl", plan_rows)
        _write_jsonl(stage_dir / "steps.jsonl", step_rows)
        _write_jsonl(stage_dir / "trajectories_sft.jsonl", trace_rows)
        if record_rows:
            _write_jsonl(stage_dir / "records.jsonl", [row.to_dict() for row in record_rows])
        if sharegpt_outputs:
            for template_name, rows in sharegpt_outputs.items():
                _write_jsonl(stage_dir / f"sft_{template_name}.jsonl", rows)

        # usage logging (best effort, unified)
        usage = {}
        if plan_agent:
            summary = collect_usage(getattr(getattr(plan_agent, "llm_client", None), "model", ""), [plan_agent])
            usage["plan_agent"] = summary.to_dict()
            logger.info(
                "LLM usage (plan_agent): model=%s calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                getattr(getattr(plan_agent, "llm_client", None), "model", ""),
                summary.call_count,
                summary.prompt_tokens,
                summary.completion_tokens,
                summary.estimated_cost,
            )
        if thought_agent:
            summary = collect_usage(getattr(getattr(thought_agent, "llm_client", None), "model", ""), [thought_agent])
            usage["thought_agent"] = summary.to_dict()
            logger.info(
                "LLM usage (thought_agent): model=%s calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                getattr(getattr(thought_agent, "llm_client", None), "model", ""),
                summary.call_count,
                summary.prompt_tokens,
                summary.completion_tokens,
                summary.estimated_cost,
            )
        if atomic_agent is not None:
            summary = collect_usage(getattr(getattr(atomic_agent, "llm_client", None), "model", ""), [atomic_agent])
            usage["atomic_agent"] = summary.to_dict()
            logger.info(
                "LLM usage (atomic_agent): model=%s calls=%s prompt_tokens=%s completion_tokens=%s est_cost=$%.4f",
                getattr(getattr(atomic_agent, "llm_client", None), "model", ""),
                summary.call_count,
                summary.prompt_tokens,
                summary.completion_tokens,
                summary.estimated_cost,
            )
        (stage_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
        logger.info("Task synthesis completed: plans=%d steps=%d", len(plan_rows), len(step_rows))
