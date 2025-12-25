from __future__ import annotations

import importlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..agents.synthesis import CompositePlanSynthesizer, CompositeThoughtSynthesizer
from ..prompts import PromptManager
from ..io.task_synthesis_loader import load_graph, load_node_library, sample_composite_paths, iter_atomic_edges
from ..llm.usage import collect_usage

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


def _load_vibe(vibe_path: Optional[str], domain: str) -> Dict[str, Any]:
    if not vibe_path:
        return {}
    try:
        payload = json.loads(Path(vibe_path).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload.get(domain) or payload.get("default") or {}
    except Exception as exc:
        logger.warning("Failed to load vibe config %s: %s", vibe_path, exc)
    return {}


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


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


def _render_sft_prompt(
    template: str,
    plan: Dict[str, Any],
    step: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> tuple[str, str]:
    global_plan_val = plan.get("global_plan") or ""
    if isinstance(global_plan_val, list):
        global_plan_bullets = "\n".join(f"- {step}" for step in global_plan_val) or "- (none)"
        global_plan_inline = " | ".join(str(step) for step in global_plan_val if step is not None)
    else:
        global_plan_bullets = str(global_plan_val) if global_plan_val else "- (none)"
        global_plan_inline = str(global_plan_val) if global_plan_val else ""
    history_bullets = "\n".join(
        f"- {h.get('thought','')} -> {h.get('action_str') or h.get('action','')}" for h in (history or [])
    ) or "- (none)"
    previous_action = step.get("previous_action") or ""
    if not previous_action and history:
        previous_action = _action_to_string(history[-1].get("action") or {})
    action_payload = step.get("action_gt") or step.get("action") or {}
    prompt_text = template.format(
        persona=plan.get("persona") or "",
        objective=plan.get("task") or "",
        global_plan_bullets=global_plan_bullets,
        current_plan_step_hint=step.get("current_plan_step", ""),
        history_bullets=history_bullets,
        observation=step.get("observation") or step.get("observation_summary") or step.get("obs") or "",
        url=step.get("url") or "",
        tabs=step.get("tabs") or "[]",
        previous_action=previous_action,
        ground_truth_action_json=json.dumps(action_payload, ensure_ascii=False),
        global_plan_bullets_inline=global_plan_inline or "...",
        current_plan_step="...",
        thought="...",
        action_string="...",
    )
    assistant_text = "\n".join(
        [
            f"<global_plan>{global_plan_inline}</global_plan>",
            f"<current_plan_step>{step.get('current_plan_step','')}</current_plan_step>",
            f"<thought>{step.get('thought','')}</thought>",
            f"<action>```{_action_to_string(action_payload)}```</action>",
        ]
    )
    return prompt_text, assistant_text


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
        prompt_manager = _build_prompt_manager(prompts_cfg, self.pm_shared)
        plan_agent = None
        thought_agent = None
        if mode != "atomic":
            plan_cls = self.stage_cfg.get("plan_agent") or "webtraverse.agents.synthesis.planning.CompositePlanSynthesizer"
            thought_cls = self.stage_cfg.get("thought_agent") or "webtraverse.agents.synthesis.planning.CompositeThoughtSynthesizer"
            plan_prompt_name = self.stage_cfg.get("plan_prompt") or "plan_synthesis"
            thought_prompt_name = self.stage_cfg.get("thought_prompt") or "thought_synthesis"
            plan_builder = prompt_manager.get_builder(plan_prompt_name) if prompt_manager else None
            thought_builder = prompt_manager.get_builder(thought_prompt_name) if prompt_manager else None
            plan_agent = _import_from_path(plan_cls)(config=agent_cfg, prompt_builder=plan_builder)
            thought_agent = _import_from_path(thought_cls)(config=agent_cfg, prompt_builder=thought_builder)
        atomic_agent = None
        if mode == "atomic":
            atomic_cls = self.stage_cfg.get("atomic_agent") or "webtraverse.agents.synthesis.atomic.AtomicSynthesizer"
            atomic_prompt = self.stage_cfg.get("atomic_prompt") or "atomic_synthesis"
            atomic_builder = prompt_manager.get_builder(atomic_prompt) if prompt_manager else None
            atomic_agent = _import_from_path(atomic_cls)(config=agent_cfg, prompt_builder=atomic_builder)

        graph = load_graph(self.graph_path)
        nodes = load_node_library(self.node_dir, graph["nodes"])
        if not nodes:
            logger.warning("TaskSynthesisRunner: node library empty at %s", self.node_dir)
            return
        stage_dir = self.run_root / "task_synthesis"
        vibe = _load_vibe(agent_cfg.get("vibe_config"), agent_cfg.get("domain") or "")
        usage_state = {
            "plan_agent": _usage_snapshot(plan_agent),
            "thought_agent": _usage_snapshot(thought_agent),
            "atomic_agent": _usage_snapshot(atomic_agent),
        }

        plan_rows: List[Dict[str, Any]] = []
        step_rows: List[Dict[str, Any]] = []
        trace_rows: List[Dict[str, Any]] = []
        sft_messages: List[Dict[str, Any]] = []
        sft_template_path = self.stage_cfg.get("sft_template") or prompts_cfg.get("sft_template") or "src/webtraverse/prompts/templates/sft_training_input.txt"
        sft_template = Path(sft_template_path).read_text(encoding="utf-8") if Path(sft_template_path).exists() else ""

        if mode == "atomic":
            edge_limit = sampler_cfg.get("edge_limit")
            for idx, payload in enumerate(iter_atomic_edges(nodes, graph["edges"], limit=edge_limit)):
                obs = payload["child"].ax_tree_text or payload["child"].html[:2000]
                action_desc = (
                    payload["action"].get("action_desc_parent")
                    or payload["action"].get("action_desc")
                    or payload["action"].get("action_template_parent")
                    or payload["action"].get("action_template")
                    or payload["action"].get("action_type")
                )
                meta = {
                    "objective": action_desc or "",
                    "url": payload["child"].url,
                    "previous_action": (
                        payload["parent"].metadata.get("action_template_parent")
                        if hasattr(payload["parent"], "metadata")
                        else ""
                    )
                    or (payload["parent"].metadata.get("action_template") if hasattr(payload["parent"], "metadata") else ""),
                    "vibe": vibe,
                    "domain": agent_cfg.get("domain"),
                    "provenance": {"edge_index": idx},
                }
                history = []
                atomic_result = atomic_agent.run(obs=obs, action=payload["action"], history=history, metadata=meta)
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
                plan_id = f"atomic-{idx}"
                plan_ctx = {
                    "task": atomic_result.get("task"),
                    "persona": atomic_result.get("persona"),
                    "global_plan": atomic_result.get("global_plan") or action_desc or atomic_result.get("task") or "",
                    "is_success": atomic_result.get("is_success"),
                    "provenance": {"edge_index": idx},
                }
                plan_row = {
                    "plan_id": plan_id,
                    "mode": "atomic",
                    "task": plan_ctx.get("task"),
                    "persona": plan_ctx.get("persona"),
                    "global_plan": plan_ctx.get("global_plan") or "",
                    "is_success": plan_ctx.get("is_success"),
                    "node_ids": [payload["parent"].node_id, payload["child"].node_id],
                    "provenance": plan_ctx.get("provenance") or {},
                }
                action_gt = payload["action"] or {}
                step_row = {
                    "plan_id": plan_id,
                    "step_index": 0,
                    "current_plan_step": atomic_result.get("current_plan_step", ""),
                    "observation_summary": atomic_result.get("observation_summary", ""),
                    "thought": atomic_result.get("thought", ""),
                    "low_level_instruction": atomic_result.get("low_level_instruction", ""),
                    "action": action_gt,
                    "previous_action": (
                        payload["parent"].metadata.get("action_template_parent")
                        or payload["parent"].metadata.get("action_desc_parent")
                        or payload["parent"].metadata.get("action_template")
                        or payload["parent"].metadata.get("action_desc")
                        or ""
                    ),
                    "observation": obs,
                    "url": payload["child"].url,
                    "node_ids": {"parent": payload["parent"].node_id, "child": payload["child"].node_id},
                }
                step_rows.append(step_row)
                plan_rows.append(plan_row)
                trace_rows.append({"plan": plan_row, "frame": step_row})
                if sft_template:
                    prompt_text, assistant_text = _render_sft_prompt(sft_template, plan_row, step_row, history=[])
                    sft_messages.append(
                        {
                            "messages": [
                                {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
                                {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                            ]
                        }
                    )
        else:
            depth_range = tuple(agent_cfg.get("depth_range", (3, 10)))
            traj_limit = sampler_cfg.get("traj_limit") or 50
            history_len = int(agent_cfg.get("history_len", 3) or 0)
            for traj_idx, path_payload in enumerate(sample_composite_paths(nodes, graph["edges"], depth_range=depth_range, limit=traj_limit)):
                meta = {
                    "vibe": vibe,
                    "domain": agent_cfg.get("domain"),
                    "provenance": {"node_ids": path_payload["node_ids"], "traj_index": traj_idx},
                    "final_hint": path_payload.get("final_hint", ""),
                }
                plan_ctx = plan_agent.run(trace_summary=path_payload["trace_summary"], metadata=meta)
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
                plan_id = f"traj-{traj_idx}"
                plan_row = {
                    "plan_id": plan_id,
                    "mode": "composite",
                    "task": plan_ctx.get("task"),
                    "persona": plan_ctx.get("persona"),
                    "global_plan": plan_ctx.get("global_plan") or "",
                    "is_success": plan_ctx.get("is_success"),
                    "node_ids": path_payload["node_ids"],
                    "provenance": plan_ctx.get("provenance") or {},
                }
                plan_rows.append(plan_row)
                history: List[Dict[str, Any]] = []
                for step_idx in range(1, len(path_payload["nodes"])):
                    parent = path_payload["nodes"][step_idx - 1]
                    child = path_payload["nodes"][step_idx]
                    action = {
                        "action_template": child.metadata.get("action_template_parent")
                        or child.metadata.get("action_template")
                        or child.metadata.get("action_desc_parent")
                        or child.metadata.get("action_desc")
                        or child.metadata.get("action_type"),
                        "action_desc": child.metadata.get("action_desc_parent") or child.metadata.get("action_desc"),
                        "action_type": child.metadata.get("action_type"),
                        "selector": child.metadata.get("selector"),
                        "target_url": child.metadata.get("target_url"),
                        "ax_id": child.metadata.get("ax_id_parent") or child.metadata.get("ax_id"),
                    }
                    obs = child.ax_tree_text or child.html[:2000]
                    actor = thought_agent.run(plan_ctx, obs, action, history=history)
                    if thought_agent:
                        current = _usage_snapshot(thought_agent)
                        delta = _usage_delta(usage_state["thought_agent"], current)
                        if delta["call_count"]:
                            logger.info(
                                "LLM usage delta (thought_agent, traj=%s step=%s): prompt=%s completion=%s calls=%s est_cost=$%.4f",
                                traj_idx,
                                step_idx - 1,
                                delta["prompt_tokens"],
                                delta["completion_tokens"],
                                delta["call_count"],
                                delta["estimated_cost"],
                            )
                            usage_state["thought_agent"] = current
                    action_str = _action_to_string(action)
                    row = {
                        "plan_id": plan_id,
                        "step_index": step_idx - 1,
                        "current_plan_step": actor.get("current_plan_step", ""),
                        "observation_summary": actor.get("observation_summary", ""),
                        "thought": actor.get("thought", ""),
                        "low_level_instruction": actor.get("low_level_instruction", ""),
                        "action": action,
                        "previous_action": _action_to_string(history[-1].get("action") or {}) if history else "",
                        "observation": obs,
                        "url": child.url,
                        "node_ids": {"parent": parent.node_id, "child": child.node_id},
                    }
                    step_rows.append(row)
                    trace_rows.append({"plan": plan_row, "frame": row})
                    history.append({"obs": obs, "action": action, "action_str": action_str, "thought": actor.get("thought", "")})
                    if sft_template:
                        prompt_text, assistant_text = _render_sft_prompt(sft_template, plan_row, row, history=history)
                        sft_messages.append(
                            {
                                "messages": [
                                    {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
                                    {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                                ]
                            }
                        )
                    if history_len > 0 and len(history) > history_len:
                        history = history[-history_len:]

        _write_jsonl(stage_dir / "plans.jsonl", plan_rows)
        _write_jsonl(stage_dir / "steps.jsonl", step_rows)
        _write_jsonl(stage_dir / "trajectories_sft.jsonl", trace_rows)
        if sft_messages:
            _write_jsonl(stage_dir / "sft_dataset.jsonl", sft_messages)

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
