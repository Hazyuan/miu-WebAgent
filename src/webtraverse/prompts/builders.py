from __future__ import annotations

import json
from dataclasses import dataclass
from textwrap import dedent
from typing import Any, Dict, List, Optional


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _format_few_shot_block(
    few_shot: List[Dict[str, Any]],
    fmt: str,
    default_output_fn: Optional[callable] = None,
) -> str:
    if not few_shot:
        return ""
    blocks: List[str] = []
    for idx, ex in enumerate(few_shot, start=1):
        if isinstance(ex, dict):
            input_text = ex.get("input") or ex.get("trace_summary") or json.dumps(ex, ensure_ascii=False)
            if "output" in ex and ex.get("output") is not None:
                output_text = ex.get("output")
            elif default_output_fn:
                output_text = default_output_fn(ex)
            else:
                output_text = ""
        else:
            input_text = str(ex)
            output_text = ""
        blocks.append(fmt.format(i=idx, input=input_text, output=output_text))
    return "\n".join(blocks)


def _render_from_template(template: Dict[str, Any], **kwargs: Any) -> tuple[str, str]:
    system_text = template.get("system") or ""
    user_template = template.get("user_template") or ""
    instruction = template.get("instruction") or ""
    output_format = template.get("output_format") or ""

    user_text = user_template.format_map(_SafeDict(**kwargs))
    if kwargs.get("few_shot_block"):
        if "{few_shot_block}" not in user_template:
            user_text = f"{kwargs['few_shot_block']}\n\n{user_text}".strip()
    if instruction:
        user_text = f"{user_text}\n\n{instruction}".strip()
    if output_format:
        user_text = f"{user_text}\n\n{output_format}".strip()
    return system_text, user_text


@dataclass
class BasePromptBuilder:
    system_override: Any = None

    def _override_text(self) -> str:
        if isinstance(self.system_override, dict):
            return str(self.system_override.get("system") or "")
        if isinstance(self.system_override, str):
            return self.system_override
        return ""

    def system_message(self) -> str:
        return self._override_text()

    @staticmethod
    def _text_block(title: str, body: str) -> Dict[str, Any]:
        return {"type": "text", "text": f"{title}\n{body}"}


class QAAnnotationPromptBuilder(BasePromptBuilder):
    """
    Build messages to generate page-based QA (info-only) using AXTree/DOM context.
    """

    def system_message(self) -> str:
        if isinstance(self.system_override, str) and self.system_override:
            return self.system_override
        return dedent(
            """\
            You are a UI assistant. Generate concise QA pairs answerable from the current page only.
            - Use visible text/labels.
            - No actions, navigation, or speculation.
            - Output JSON: {"qa": [{"q": "...", "a": "..."}]}.
            - Prefer diversity: entities, attributes, counts, statuses.
            """
        )

    def build_messages(self, url: str, axtree: str, dom: str) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        user = {
            "role": "user",
            "content": [
                self._text_block("# URL", url),
                self._text_block("# AXTree", axtree or "(empty)"),
                self._text_block("# DOM snippet", dom[:4000] if dom else "(empty)"),
                {"type": "text", "text": 'Respond JSON only: {"qa": [{"q": "...", "a": "..."}]}'},
            ],
        }
        return [sys, user]


class ActionSemanticPromptBuilder(BasePromptBuilder):
    """
    Build messages to annotate a single action (bid-based) with a short semantic.
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You annotate ONE web action (WebArena/BrowserGym, bid-based).
            - Always describe what the action does using the action template + element text.
            - Navigation: mention destination/section (use target_url if present).
            - Filling: mention the field and value if present.
            - Never answer "no action" or "not provided".
            - Output JSON only: {"semantic": "..."}.
            """
        )

    def build_messages(self, current_url: str, action_template: str, element_text: str, target_url: str, axtree: str) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        user = {
            "role": "user",
            "content": [
                self._text_block("# Current URL", current_url),
                self._text_block("# Action Template", action_template),
                self._text_block("# Element Text", element_text or "(none)"),
                self._text_block("# Target URL", target_url or "(none)"),
                self._text_block("# AXTree", axtree or "(empty)"),
                {"type": "text", "text": 'Respond JSON only: {"semantic": "..."}'},
            ],
        }
        return [sys, user]


class TaskSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages to synthesize a high-level instruction from a path of actions.
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You are a GUI web agent expert. Given a traversal path (start/end URLs + per-step semantics),
            write ONE realistic high-level task (like SynthAgent HighLevelTask) PLUS a concrete sub-instruction
            that is immediately actionable on the final page.

            Guidelines:
            - Use provided site-specific insight templates (if any) as inspiration; keep tasks grounded in the actual path semantics.
            - Ground the task in the provided path semantics/element text; do not invent entities not implied.
            - Keep the task standalone (no references to "current page"); make it executable in the site context.
            - Difficulty scales with path length: longer paths → more specific multi-hop goals; short paths → simple nav/info.
            - Task types: information seeking, navigation, or content/settings modification.
            - Be specific about destination/section/field/value when implied, but avoid hallucinating extra constraints.
            - Output strictly JSON: {"high_level_instruction": "...", "sub_instruction": "...", "analysis": "...", "start_url": "..."}.
            """
        )

    def build_messages(
        self,
        start_url: str,
        end_url: str,
        path: List[Dict[str, Any]],
        difficulty: int,
        insight_templates: str | None = None,
    ) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        path_str = json.dumps(path, ensure_ascii=False)
        path_lines = []
        for idx, step in enumerate(path, start=1):
            semantic = (
                step.get("semantic")
                or step.get("action_desc_parent")
                or step.get("action_desc")
                or step.get("action_template_parent")
                or step.get("action_template")
                or step.get("action")
                or ""
            )
            src = step.get("source", {}).get("url") or step.get("from_url") or ""
            tgt = step.get("target", {}).get("url") or step.get("to_url") or ""
            path_lines.append(f"{idx}. {semantic} | from={src} -> to={tgt}")

        user = {
            "role": "user",
            "content": [
                self._text_block("# Start URL", start_url),
                self._text_block("# End URL", end_url),
                self._text_block("# Path depth/len", str(difficulty)),
                self._text_block("# Path (detailed JSON)", path_str),
                self._text_block("# Path (concise)", "\n".join(path_lines) or "(empty)"),
                *( [self._text_block("# Insight templates (site-specific)", insight_templates)] if insight_templates else [] ),
                {
                    "type": "text",
                    "text": (
                        'Respond JSON only: {"high_level_instruction": "...", "sub_instruction": "...", '
                        '"analysis": "...", "start_url": "<use Start URL>"}'
                    ),
                },
            ],
        }
        return [sys, user]


class PageTasksPromptBuilder(BasePromptBuilder):
    """
    Build messages to extract per-page actionable elements and in-page questions (Go-Browse style page tasks).
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You analyze a single web page and output:
            - key_actions: list of actionable elements with intent, e.g., {"element": "button Create", "intent": "create a repo"}.
            - page_qa: short question/answer pairs answerable from this page.
            Use the accessibility tree and URL only; be concise and factual. Output JSON: {"key_actions":[...], "page_qa":[{"q":"...","a":"..."}]}.
            """
        )

    def build_messages(self, url: str, axtree: str) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        user = {
            "role": "user",
            "content": [
                self._text_block("# URL", url),
                self._text_block("# Accessibility tree", axtree or "(empty)"),
                {"type": "text", "text": 'Respond JSON only: {"key_actions":[...], "page_qa":[{"q":"...","a":"..."}]}'},
            ],
        }
        return [sys, user]


class CategorySelectionPromptBuilder(BasePromptBuilder):
    """
    Build messages for element categorization + sampling (used by CategoryLLMPolicy).
    """

    def __init__(self, system_override: Any = None, site_guidance: Optional[Dict[str, Any]] = None):
        super().__init__(system_override=system_override)
        self.site_guidance = site_guidance or {}

    def _format_guidance_block(self) -> List[str]:
        guide = self.site_guidance or {}
        if not guide:
            return []
        lines: List[str] = []
        identity = guide.get("identity") or ""
        if identity:
            lines.append(f"Identity: {identity}")
        intent_focus = guide.get("intent_focus") or []
        if intent_focus:
            lines.append("Intent focus:")
            for item in intent_focus:
                lines.append(f"- {item}")
        exploration_flow = guide.get("exploration_flow") or []
        if exploration_flow:
            lines.append("Exploration flow:")
            for item in exploration_flow:
                lines.append(f"- {item}")
        guardrails = guide.get("guardrails") or []
        if guardrails:
            lines.append("Guardrails:")
            for item in guardrails:
                lines.append(f"- {item}")
        signals = guide.get("signals") or {}
        if signals:
            lines.append("Signals:")
            for key, values in signals.items():
                if not values:
                    continue
                if isinstance(values, list):
                    lines.append(f"- {key}: {', '.join(values)}")
                else:
                    lines.append(f"- {key}: {values}")
        return lines

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You categorize interactive elements by functional similarity (not by click/type).
            - Group elements into meaningful functional categories (navigation sections, tabs, filters, dropdowns, settings, rows, etc.).
            - Choose only from the provided candidates.
            - Goal: maximize coverage while avoiding repetition.

            Use the stage hint:
            - base/url stage: favor actions that open meaningful, distinct URLs (new sections/pages).
            - fine-grained stage: favor in-page controls that change state/AXTree without URL changes (tabs, dropdowns, expanders, filters).

            Output JSON only: {"selection": [{"category": "...", "elements": [{"element_id": "...", "value": ""}]}]}.
            - element_id must come from the candidates (AXTree id/ax_id).
            - Provide a short value only when TYPE is appropriate; otherwise keep value empty.
            - TYPE value should be realistic and match the field label/placeholder (avoid generic "text").
            - Do NOT worry about limits; the system will cap per-category and total counts.
            """
        )

    def build_messages(
        self,
        interactions: List[Dict[str, str]],
        per_page: int,
        max_per_category: int,
        phase: Optional[str] = None,
        axtree_text: Optional[str] = None,
        input_mode: str = "axtree+actions",
    ) -> List[Dict[str, Any]]:
        phase_lc = (phase or "").lower()
        sys_text = self.system_message()
        if phase_lc.startswith("base"):
            sys_text += "\nStage: base/url. Prioritize links that open new URLs/sections."
        elif phase_lc.startswith("fine"):
            sys_text += "\nStage: fine-grained. Prioritize in-page controls (dropdowns, sidebars, tabs, expanders) and search/type."
        sys = {"role": "system", "content": [{"type": "text", "text": sys_text}]}
        lines = []
        input_mode_lc = (input_mode or "").lower()
        include_axtree = input_mode_lc not in {"actions_only", "candidates_only", "nodes_only"}
        no_action_list = input_mode_lc in {"axtree_only", "axtree+intent", "axtree_intent", "axtree_guided", "intent_only", "guided"}
        include_actions = not no_action_list
        guidance_lines = self._format_guidance_block()
        if guidance_lines:
            lines.append("Site guidance:")
            lines.extend(guidance_lines)
        if include_axtree and axtree_text:
            lines.append("AXTree:")
            lines.append(axtree_text)
        if include_actions:
            lines.append("Actionable nodes (from the same AXTree observation):")
            for inter in interactions:
                lines.append(
                    f"id='{inter.get('ax_id')}' text='{inter.get('description')}' "
                    f"target_url='{inter.get('target_url')}' action_type='{inter.get('action_type')}'"
                )
        else:
            lines.append("No candidate list is provided. Select element ids directly from the AXTree lines (e.g., [123]).")
            lines.append(
                "Focus on interactive roles: link, button, textbox, combobox, listbox, checkbox, tab, menuitem, option, row, item."
            )
        user = {"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]}
        return [sys, user]




class PlanSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages to infer task/role/global plan from a trajectory summary + role guidance.
    """

    def system_message(self, vibe_system: str = "") -> str:
        base_sys = dedent(
            """\
            You are an expert Web Task Reverse-Engineer.
            Your goal is to infer a realistic, concrete user task and role from a navigation trajectory.

            Output strict JSON: {"task": "...", "role": "...", "global_plan": "...", "is_success": bool}. The global_plan must be a single narrative string (not a list).
            """
        )
        if isinstance(self.system_override, str) and self.system_override:
            return self.system_override
        return f"{vibe_system}\n\n{base_sys}".strip() if vibe_system else base_sys

    def build_messages(
        self, 
        trace_summary: str, 
        final_hint: str, 
        vibe: Optional[Dict[str, Any]] = None, 
        domain: str = "",
        plan_pool_size: int = 1,
    ) -> List[Dict[str, Any]]:
        vibe = vibe or {}
        if isinstance(self.system_override, dict):
            tmpl = self.system_override
            fmt = tmpl.get("few_shot_format") or "Example {i} Input:\n{input}\nExample {i} Output:\n{output}"

            def _default_output(ex: Dict[str, Any]) -> str:
                payload = {
                    "task": ex.get("task") or "",
                    "role": ex.get("role") or "",
                    "global_plan": ex.get("global_plan") or ex.get("behavior_pattern") or "",
                }
                return json.dumps(payload, ensure_ascii=False)

            raw_examples = vibe.get("few_shot_examples") or []
            few_shot_examples = []
            for ex in raw_examples:
                if isinstance(ex, dict):
                    trace_val = ex.get("trace_summary")
                    if isinstance(trace_val, list) and "input" not in ex:
                        ex = dict(ex)
                        ex["input"] = "\n".join(str(t) for t in trace_val)
                few_shot_examples.append(ex)
            few_shot_block = _format_few_shot_block(few_shot_examples, fmt, default_output_fn=_default_output)
            system_text, user_text = _render_from_template(
                tmpl,
                domain=domain or "",
                trace_summary=trace_summary or "",
                final_hint=final_hint or "",
                system_vibe=vibe.get("system_role") or vibe.get("system_vibe") or "",
                few_shot_block=few_shot_block,
                plan_pool_size=plan_pool_size,
            )
            sys = {"role": "system", "content": [{"type": "text", "text": system_text}]}
            user = {"role": "user", "content": [{"type": "text", "text": user_text}]}
            return [sys, user]
        
        # 1. System Message Construction
        sys_text = self.system_message(vibe.get("system_role") or vibe.get("system_vibe", ""))
        sys = {"role": "system", "content": [{"type": "text", "text": sys_text}]}
        
        # 2. User Content Construction
        user_blocks = []
        
        # Domain Context
        if domain:
            user_blocks.append(self._text_block("Domain", domain))

        role_candidates = vibe.get("role_candidates") or vibe.get("roles") or []
        if role_candidates:
            if isinstance(role_candidates[0], dict):
                role_lines = [rc.get("name") or rc.get("role") or "" for rc in role_candidates]
            else:
                role_lines = [str(rc) for rc in role_candidates]
            role_lines = [line for line in role_lines if line]
            if role_lines:
                user_blocks.append(self._text_block("Role Candidates", "\n".join(role_lines)))
            
        # Few-shot Examples (Crucial for Vibe)
        few_shots = vibe.get("few_shot_examples") or []
        if few_shots:
            examples_str = ""
            for i, ex in enumerate(few_shots):
                trace_val = ex.get("trace_summary", "")
                if isinstance(trace_val, list):
                    trace_val = "\n".join(str(t) for t in trace_val)
                examples_str += f"Example {i+1}:\n"
                examples_str += f"Trace: {trace_val}\n"
                examples_str += (
                    "Output: "
                    + json.dumps(
                        {
                            "task": ex.get("task", ""),
                            "role": ex.get("role", ""),
                            "global_plan": ex.get("global_plan") or ex.get("behavior_pattern", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )
            user_blocks.append(self._text_block("Reference Examples", examples_str))

        # Main Input
        user_blocks.append(self._text_block("User Trajectory (Action History)", trace_summary or "(empty)"))
        user_blocks.append(self._text_block("Final State Hint", final_hint or "(empty)"))
        
        # Strict Output Instruction
        user_blocks.append({
            "type": "text", 
            "text": dedent("""\
                Analyze the trajectory. 
                1. Infer a specific, realistic Task. 
                2. Assign a site-appropriate Role. 
                3. Write a long-range Global Plan as a single narrative (multi-sentence).
                4. Determine Success.
                
                Respond with JSON only.
            """)
        })

        user = {"role": "user", "content": user_blocks}
        return [sys, user]


class ThoughtSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages to reason about one step given plan context and observation.
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You are the cognitive engine of an advanced Web Agent.
            You are executing a High-Level Task under a specific Role.
            Your goal: Percieve the state, align with the Global Plan, and justify the next action.

            Output strict JSON: {"current_plan": "...", "observation_summary": "...", "reasoning": "...", "low_level_instruction": "...", "action": {...}}.
            """
        )

    def build_messages(
        self,
        plan_context: Dict[str, Any],
        obs: str,
        action: Dict[str, Any],
        history: List[Dict[str, Any]],
        url: str = ""
    ) -> List[Dict[str, Any]]:
        if isinstance(self.system_override, dict):
            tmpl = self.system_override
            global_plan_val = plan_context.get("global_plan", "")
            if isinstance(global_plan_val, list):
                global_plan_lines = "\n".join(f"- {step}" for step in (global_plan_val or []))
            else:
                global_plan_lines = str(global_plan_val or "")
            history_block = "\n".join(
                f"- {h.get('action_str') or h.get('action') or ''}" for h in (history or [])[-3:]
            )
            system_text, user_text = _render_from_template(
                tmpl,
                persona=plan_context.get("role") or plan_context.get("persona") or "",
                task=plan_context.get("task") or "",
                global_plan=global_plan_lines,
                history_block=history_block,
                obs_axtree_excerpt=(obs or "")[:16000],
                url=url or "",
                target_action_json=json.dumps(action or {}, ensure_ascii=False),
            )
            sys = {"role": "system", "content": [{"type": "text", "text": system_text}]}
            user = {"role": "user", "content": [{"type": "text", "text": user_text}]}
            return [sys, user]

        # 1. System Message
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        
        # 2. User Content
        user_blocks = []

        # Context: Persona & Plan
        context_str = f"Role: {plan_context.get('role', plan_context.get('persona', 'Agent'))}\n"
        context_str += f"Task: {plan_context.get('task', 'Unknown')}\n"
        context_str += "Global Plan:\n"
        global_plan_val = plan_context.get("global_plan", "")
        if isinstance(global_plan_val, list):
            for i, step in enumerate(global_plan_val):
                context_str += f"{i+1}. {step}\n"
        else:
            context_str += f"{global_plan_val}\n"
        user_blocks.append(self._text_block("Agent Context", context_str))

        # State: History & Observation
        if history:
            hist_str = "\n".join([f"- {h.get('action_str', 'action')}" for h in history[-3:]])
            user_blocks.append(self._text_block("Recent History", hist_str))
        
        obs_content = f"URL: {url}\n\n{obs[:16000]}" # Truncate to avoid context overflow
        user_blocks.append(self._text_block("Current Observation (Accessibility Tree)", obs_content))

        # Target: The Ground Truth
        action_str = json.dumps(action, ensure_ascii=False)
        user_blocks.append(self._text_block("Target Action (Ground Truth)", action_str))

        # Instruction
        user_blocks.append({
            "type": "text",
            "text": dedent("""\
                You MUST justify why this Target Action is the correct next move.
                1. Identify the 'current_plan' from the Global Plan.
                2. Summarize the 'observation' relevant to this step.
                3. Provide 'reasoning': Connect the Plan -> Observation -> Action.
                4. Generate a 'low_level_instruction' for the action.

                Respond with JSON only.
            """)
        })

        user = {"role": "user", "content": user_blocks}
        return [sys, user]


class AtomicSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages for atomic single-step synthesis (task only).
    """

    def system_message(self) -> str:
        if isinstance(self.system_override, str) and self.system_override:
            return self.system_override
        return dedent(
            """\
            You are a web task labeler.
            You must infer a SINGLE-step task description for the next move.

            Output JSON only: {"task": "..."}.
            """
        )

    def build_messages(
        self,
        obs: str,
        action: Dict[str, Any],
        history: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        metadata = metadata or {}
        if isinstance(self.system_override, dict):
            tmpl = self.system_override
            obs_text = obs or ""
            obs_lines = obs_text.splitlines()
            head_lines = int(metadata.get("obs_head_lines") or 60)
            tail_lines = int(metadata.get("obs_tail_lines") or 60)
            head_lines = max(0, head_lines)
            tail_lines = max(0, tail_lines)
            observation_top = "\n".join(obs_lines[:head_lines]) if head_lines else ""
            if tail_lines:
                if len(obs_lines) <= head_lines + tail_lines:
                    observation_bottom = "\n".join(obs_lines[head_lines:])
                else:
                    observation_bottom = "\n".join(obs_lines[-tail_lines:])
            else:
                observation_bottom = ""
            history_block = "\n".join(
                f"- {h.get('action_str') or h.get('action') or ''}" for h in (history or [])[-2:]
            )
            template_kwargs = {
                "objective": metadata.get("objective") or "",
                "observation": obs_text[:16000],
                "url": metadata.get("url") or "",
                "previous_action": metadata.get("previous_action") or "",
                "ground_truth_action_json": json.dumps(action or {}, ensure_ascii=False),
                "history_block": history_block,
            }
            template_kwargs.update(metadata)
            template_kwargs.setdefault("observation_top", observation_top)
            template_kwargs.setdefault("observation_bottom", observation_bottom)
            template_kwargs.setdefault("qa_question", metadata.get("qa_question") or "")
            template_kwargs.setdefault("qa_answer", metadata.get("qa_answer") or "")
            template_kwargs.setdefault("field_id", metadata.get("field_id") or "")
            template_kwargs.setdefault("field_role", metadata.get("field_role") or "")
            template_kwargs.setdefault("field_label", metadata.get("field_label") or "")
            template_kwargs.setdefault("field_value", metadata.get("field_value") or "")
            template_kwargs.setdefault("action_semantic", metadata.get("action_semantic") or "")
            system_text, user_text = _render_from_template(
                tmpl,
                **template_kwargs,
            )
            sys = {"role": "system", "content": [{"type": "text", "text": system_text}]}
            user = {"role": "user", "content": [{"type": "text", "text": user_text}]}
            return [sys, user]

        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        user_blocks = [
            self._text_block("# Objective (optional)", metadata.get("objective") or "(none)"),
            self._text_block("# Observation (excerpt)", (obs or "")[:16000]),
            self._text_block("# Ground truth action", json.dumps(action or {}, ensure_ascii=False)),
        ]
        if history:
            user_blocks.append(self._text_block("# Recent history", json.dumps(history[-2:], ensure_ascii=False)))
        user_blocks.append(
            {
                "type": "text",
                "text": (
                    "Infer a concise single-step task description and output JSON only: "
                    "{\"task\": \"...\"}."
                ),
            }
        )
        user = {"role": "user", "content": user_blocks}
        return [sys, user]

# class PlanSynthesisPromptBuilder(BasePromptBuilder):
#     """
#     Build messages to infer task/persona/global plan from a trajectory summary + vibe.
#     """

#     def system_message(self) -> str:
#         if self.system_override:
#             return self.system_override
#         return dedent(
#             """\
#             You are a planning expert for web agents. Infer the user's goal/persona and 3-6 step global plan from a trajectory.
#             - Use provided vibe as style/background.
#             - Keep plan steps actionable and specific to the site.
#             - Output JSON only: {"task": "...", "global_plan": ["step1",...], "persona": "...", "is_success": <bool|null>}.
#             """
#         )

#     def build_messages(self, trace_summary: str, final_hint: str, vibe: Optional[Dict[str, Any]] = None, domain: str = "") -> List[Dict[str, Any]]:
#         vibe = vibe or {}
#         sys_text = self.system_message()
#         if vibe.get("system_vibe"):
#             sys_text = f"{vibe.get('system_vibe')}\n{sys_text}"
#         sys = {"role": "system", "content": [{"type": "text", "text": sys_text}]}
#         user_blocks = [
#             self._text_block("# Domain", domain or "(unknown)"),
#             self._text_block("# Trace summary", trace_summary or "(empty)"),
#             self._text_block("# Final state hint", final_hint or "(empty)"),
#         ]
#         few_shot = vibe.get("few_shot_examples") or []
#         if few_shot:
#             user_blocks.append(self._text_block("# Few-shot examples", json.dumps(few_shot, ensure_ascii=False)))
#         user_blocks.append({"type": "text", "text": 'Respond JSON only: {"task":"...","global_plan":["..."],"persona":"...","is_success":true/false/null}'})
#         user = {"role": "user", "content": user_blocks}
#         return [sys, user]


# class ThoughtSynthesisPromptBuilder(BasePromptBuilder):
#     """
#     Build messages to reason about one step given plan context and observation.
#     """

#     def system_message(self) -> str:
#         if self.system_override:
#             return self.system_override
#         return dedent(
#             """\
#             You are the inner monologue of a web agent. Given persona/task/global_plan and one action, explain which plan step it advances.
#             Output JSON only: {"current_plan_step":"...","observation_summary":"...","thought":"...","low_level_instruction":"...","action":{...}}.
#             """
#         )

#     def build_messages(
#         self,
#         plan_context: Dict[str, Any],
#         obs: str,
#         action: Dict[str, Any],
#         history: List[Dict[str, Any]],
#     ) -> List[Dict[str, Any]]:
#         sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
#         user_blocks = [
#             self._text_block("# Persona", plan_context.get("persona") or "(none)"),
#             self._text_block("# Task", plan_context.get("task") or "(none)"),
#             self._text_block("# Global plan", json.dumps(plan_context.get("global_plan") or [], ensure_ascii=False)),
#         ]
#         if history:
#             user_blocks.append(self._text_block("# Recent history", json.dumps(history[-3:], ensure_ascii=False)))
#         user_blocks.extend(
#             [
#                 self._text_block("# Observation (excerpt)", (obs or "")[:4000]),
#                 self._text_block("# Ground truth action", json.dumps(action or {}, ensure_ascii=False)),
#                 {
#                     "type": "text",
#                     "text": (
#                         'Choose the active plan step, summarize the observation, explain why this action is correct, '
#                         'and emit a low_level_instruction. Respond JSON only: '
#                         '{"current_plan_step":"...","observation_summary":"...","thought":"...","low_level_instruction":"...","action":{...}}'
#                     ),
#                 },
#             ]
#         )
#         user = {"role": "user", "content": user_blocks}
#         return [sys, user]
