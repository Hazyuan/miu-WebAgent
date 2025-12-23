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
            semantic = step.get("semantic") or step.get("action_desc") or step.get("action_template") or step.get("action") or ""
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

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You plan actions for a web exploration agent with a small action space:
            - Allowed actions: click [id] (trigger/visit) and type [id] [content] (fill text).
            - Choose only from the provided candidates; stay within per_page and per-category limits.

            Use the stage hint:
            - base/url stage: favor actions that open meaningful, distinct URLs (new sections/pages).
            - fine-grained stage: favor in-page controls that change state/AXTree without URL changes (tabs, dropdowns, expanders, filters).

            Output JSON only: {"selection": [{"category": "...", "indexes": [int, ...]}, ...]}.
            """
        )

    def build_messages(
        self,
        page_summary: str,
        interactions: List[Dict[str, str]],
        per_page: int,
        max_per_category: int,
        phase: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        stage_note = "fine-grained (in-page state exploration)" if (phase or "").lower().startswith("fine") else "base/url (push to new URLs)"
        lines = []
        lines.append(f"Stage hint: {stage_note}")
        lines.append(f"Current page: {page_summary or 'N/A'}")
        lines.append("Candidates (index, type, text, selector, target_url):")
        for idx, inter in enumerate(interactions):
            lines.append(
                f"[{idx}] type={inter.get('action_type')} text='{inter.get('description')}' selector='{inter.get('selector')}' target_url='{inter.get('target_url')}'"
            )
        lines.append(
            f"Return JSON selection with per-category count <= {max_per_category} and total count <= {per_page} (0-based indexes)."
        )
        user = {"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]}
        return [sys, user]


class AXTreeSelectionPromptBuilder(BasePromptBuilder):
    """
    Build messages for AXTree-first selection with element ids.
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You are an expert web exploration planner using AXTree element ids.
            Choose only from the provided elements and return actions using those ids.

            Output JSON only: {"selection":[{"category":"...","actions":[{"action":"CLICK|TYPE","element_id":int,"value":""}]}]}.
            - Total actions <= per_page; per category actions <= max_per_category.
            - For TYPE, provide a meaningful value.
            - Avoid actions marked explored/unclickable in the selection context.
            """
        )

    def build_messages(
        self,
        page_url: str,
        elements: List[Dict[str, Any]],
        per_page: int,
        max_per_category: int,
        selection_context: Optional[Dict[str, Any]] = None,
        phase: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        phase_desc = ""
        if phase:
            phase_desc = "fine-grained (prefer in-page state change)" if phase.lower().startswith("fine") else "base/url (prefer new sections)"
        lines = []
        lines.append(f"Current URL: {page_url}")
        if phase_desc:
            lines.append(f"Stage hint: {phase_desc}")
        lines.append(f"Top-k requested: {per_page} (max per category: {max_per_category})")
        lines.append("Selection context (JSON):")
        lines.append(json.dumps(selection_context or {}, ensure_ascii=False))
        lines.append("Elements (id, role, name, url, text):")
        for idx, el in enumerate(elements):
            lines.append(
                f"[{idx}] id={el.get('id')} role='{el.get('role')}' name='{el.get('name')}' url='{el.get('url')}' text='{el.get('text')}'"
            )
        lines.append(
            'Respond JSON only: {"selection":[{"category":"...","actions":[{"action":"CLICK|TYPE","element_id":int,"value":""}]}]}'
        )
        user = {"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]}
        return [sys, user]


class ActionSelectionPromptBuilder(BasePromptBuilder):
    """
    Build messages for selecting next actions from candidates.
    """

    def system_message(self) -> str:
        override = self._override_text()
        if override:
            return override
        return dedent(
            """\
            You are an expert web exploration planner. Use ONLY the provided candidate actions:
            - click [id] (trigger/open an element)
            - type [id] [content] (fill text)

            Output JSON only: {"indexes":[...], "rationale":"..."}.

            Priorities (high -> low):
            1) Actions likely to reveal new content or state changes (tabs, filters, expanders, menus, pagination).
            2) Navigational actions that lead to new sections/pages within the site.
            3) Useful form interactions that reveal content (search, sort).

            Avoid:
            - Candidates marked as explored/unclickable.
            - Redundant actions that likely keep the page unchanged.

            If nothing is worthwhile, return {"indexes": [], "rationale": "..."}.
            """
        )

    def build_messages(
        self,
        page_url: str,
        node_trace: List[str],
        interactions: List[Dict[str, Any]],
        selection_context: Dict[str, Any],
        top_k: int,
        axtree_text: Optional[str] = None,
        phase: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        lines = []
        lines.append(f"Current URL: {page_url}")
        if phase:
            phase_desc = "fine-grained (prefer in-page state change even if URL stays the same)" if phase.lower().startswith("fine") else "base/url (prefer navigation to new URLs/sections)"
            lines.append(f"Stage hint: {phase_desc}")
        if node_trace:
            lines.append("Action trace:")
            lines.extend([f"- {step}" for step in node_trace[-6:]])
        lines.append(f"Top-k requested: {top_k}")
        if axtree_text:
            lines.append("AXTree (truncated):")
            lines.append(axtree_text[:4000])
        lines.append("Selection context (JSON):")
        lines.append(json.dumps(selection_context or {}, ensure_ascii=False))
        lines.append("Candidates:")
        for idx, inter in enumerate(interactions):
            lines.append(
                f"[{idx}] type={inter.get('action_type')} text='{inter.get('description')}' "
                f"selector='{inter.get('selector')}' target_url='{inter.get('target_url')}' ax_id='{inter.get('ax_id')}'"
            )
        lines.append('Respond JSON only: {"indexes":[...], "rationale":"..."}')
        user = {"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]}
        return [sys, user]


class PlanSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages to infer task/persona/global plan from a trajectory summary + vibe.
    """

    def system_message(self, vibe_system: str = "") -> str:
        base_sys = dedent(
            """\
            You are an expert User Behavior Analyst and Strategic Planner for web agents.
            Your goal is to reverse-engineer a user's high-level intent based on their navigation trajectory.

            Output strict JSON: {"task": "...", "persona": "...", "global_plan": "...", "is_success": bool}. The global_plan must be a single narrative string (not a list).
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
        domain: str = ""
    ) -> List[Dict[str, Any]]:
        vibe = vibe or {}
        if isinstance(self.system_override, dict):
            tmpl = self.system_override
            fmt = tmpl.get("few_shot_format") or "Example {i} Input:\n{input}\nExample {i} Output:\n{output}"

            def _default_output(ex: Dict[str, Any]) -> str:
                payload = {
                    "task": ex.get("task") or ex.get("role") or "",
                    "persona": ex.get("persona") or "",
                    "global_plan": ex.get("global_plan") or ex.get("behavior_pattern") or "",
                }
                return json.dumps(payload, ensure_ascii=False)

            few_shot_block = _format_few_shot_block(vibe.get("few_shot_examples") or [], fmt, default_output_fn=_default_output)
            system_text, user_text = _render_from_template(
                tmpl,
                domain=domain or "",
                trace_summary=trace_summary or "",
                final_hint=final_hint or "",
                system_vibe=vibe.get("system_vibe") or "",
                few_shot_block=few_shot_block,
            )
            sys = {"role": "system", "content": [{"type": "text", "text": system_text}]}
            user = {"role": "user", "content": [{"type": "text", "text": user_text}]}
            return [sys, user]
        
        # 1. System Message Construction
        sys_text = self.system_message(vibe.get("system_vibe", ""))
        sys = {"role": "system", "content": [{"type": "text", "text": sys_text}]}
        
        # 2. User Content Construction
        user_blocks = []
        
        # Domain Context
        if domain:
            user_blocks.append(self._text_block("Domain", domain))
            
        # Few-shot Examples (Crucial for Vibe)
        few_shots = vibe.get("few_shot_examples") or []
        if few_shots:
            examples_str = ""
            for i, ex in enumerate(few_shots):
                examples_str += f"Example {i+1}:\n"
                examples_str += f"Trace: {ex.get('trace_summary', '')}\n"
                examples_str += f"Output: {json.dumps({'task': ex.get('role', ''), 'plan': ex.get('behavior_pattern', '')}, ensure_ascii=False)}\n\n"
            user_blocks.append(self._text_block("Reference Examples", examples_str))

        # Main Input
        user_blocks.append(self._text_block("User Trajectory (Action History)", trace_summary or "(empty)"))
        user_blocks.append(self._text_block("Final State Hint", final_hint or "(empty)"))
        
        # Strict Output Instruction
        user_blocks.append({
            "type": "text", 
            "text": dedent("""\
                Analyze the trajectory. 
                1. Infer the specific Task. 
                2. Assign a Persona. 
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
            You are executing a High-Level Task under a specific Persona.
            Your goal: Percieve the state, align with the Global Plan, and justify the next action.

            Output strict JSON: {"current_plan_step": "...", "observation_summary": "...", "thought": "...", "low_level_instruction": "...", "action": {...}}.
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
                persona=plan_context.get("persona") or "",
                task=plan_context.get("task") or "",
                global_plan=global_plan_lines,
                history_block=history_block,
                obs_axtree_excerpt=(obs or "")[:6000],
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
        context_str = f"Persona: {plan_context.get('persona', 'Agent')}\n"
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
        
        obs_content = f"URL: {url}\n\n{obs[:6000]}" # Truncate to avoid context overflow
        user_blocks.append(self._text_block("Current Observation (Accessibility Tree)", obs_content))

        # Target: The Ground Truth
        action_str = json.dumps(action, ensure_ascii=False)
        user_blocks.append(self._text_block("Target Action (Ground Truth)", action_str))

        # Instruction
        user_blocks.append({
            "type": "text",
            "text": dedent("""\
                You MUST justify why this Target Action is the correct next move.
                1. Identify the 'current_plan_step' from the Global Plan.
                2. Summarize the 'observation' relevant to this step.
                3. Provide 'thought' (reasoning): Connect the Plan -> Observation -> Action.
                4. Generate a 'low_level_instruction' for the action.

                Respond with JSON only.
            """)
        })

        user = {"role": "user", "content": user_blocks}
        return [sys, user]


class AtomicSynthesisPromptBuilder(BasePromptBuilder):
    """
    Build messages for atomic single-step synthesis (task + thought + action).
    """

    def system_message(self) -> str:
        if isinstance(self.system_override, str) and self.system_override:
            return self.system_override
        return dedent(
            """\
            You are an autonomous intelligent agent navigating a web browser.
            You must infer a SINGLE-step task and provide thought/action for the next move.

            Output JSON only with fields:
            {"task": "...", "persona": "...", "observation_summary": "...", "thought": "...",
             "low_level_instruction": "...", "action": {...}}.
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
            history_block = "\n".join(
                f"- {h.get('action_str') or h.get('action') or ''}" for h in (history or [])[-2:]
            )
            system_text, user_text = _render_from_template(
                tmpl,
                objective=metadata.get("objective") or "",
                observation=(obs or "")[:6000],
                url=metadata.get("url") or "",
                previous_action=metadata.get("previous_action") or "",
                ground_truth_action_json=json.dumps(action or {}, ensure_ascii=False),
                history_block=history_block,
            )
            sys = {"role": "system", "content": [{"type": "text", "text": system_text}]}
            user = {"role": "user", "content": [{"type": "text", "text": user_text}]}
            return [sys, user]

        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        user_blocks = [
            self._text_block("# Objective (optional)", metadata.get("objective") or "(none)"),
            self._text_block("# Observation (excerpt)", (obs or "")[:4000]),
            self._text_block("# Ground truth action", json.dumps(action or {}, ensure_ascii=False)),
        ]
        if history:
            user_blocks.append(self._text_block("# Recent history", json.dumps(history[-2:], ensure_ascii=False)))
        user_blocks.append(
            {
                "type": "text",
                "text": (
                    "Summarize observation, justify the action, and output JSON only "
                    "with task/persona/global_plan + thought/action fields."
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
