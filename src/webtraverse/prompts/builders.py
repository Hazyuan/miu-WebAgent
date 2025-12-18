from __future__ import annotations

import json
from dataclasses import dataclass
from textwrap import dedent
from typing import Any, Dict, List, Optional


@dataclass
class BasePromptBuilder:
    system_override: str | None = None

    def system_message(self) -> str:
        return self.system_override or ""

    @staticmethod
    def _text_block(title: str, body: str) -> Dict[str, Any]:
        return {"type": "text", "text": f"{title}\n{body}"}


class QAAnnotationPromptBuilder(BasePromptBuilder):
    """
    Build messages to generate page-based QA (info-only) using AXTree/DOM context.
    """

    def system_message(self) -> str:
        if self.system_override:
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
        if self.system_override:
            return self.system_override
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
        if self.system_override:
            return self.system_override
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
        if self.system_override:
            return self.system_override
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
    Build messages for element分类+限流（CategoryLLMPolicy 使用）。
    """

    def system_message(self) -> str:
        if self.system_override:
            return self.system_override
        return dedent(
            """\
            你是网页探索代理的动作规划器，需要在“覆盖多样入口”与“避免重复”之间平衡地选择有限交互。
            目标：在 budget 内挑选能扩展探索范围的代表性元素。
            硬性约束：
            - 总返回索引数 <= per_page，且每个 category 的 indexes 数量 <= max_per_category。
            - 必须输出合法 JSON：{"selection": [{"category": "...", "indexes": [int, ...]}, ...]}，无额外文本。
            选择优先级（从高到低）：
            1) 会导航到新页面/新功能的入口（主页/目录/详情/配置/管理/搜索/过滤/登录/账户/设置）。
            2) 可展开更多内容或切换视图的控件（Tab/下拉/分页/筛选）。
            3) 仅在当前页提交数据但不跳转的按钮（低优先）。
            4) 明显重复或同质项仅保留代表样本。
            降低/过滤：
            - 避免大量同质商品/CTA（如重复“加入购物车/愿望单”）。
            - 跳过无意义或空文本的元素。
            - 非站内或无 target 的弱导航优先级降低。
            """
        )

    def build_messages(self, page_summary: str, interactions: List[Dict[str, str]], per_page: int, max_per_category: int) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        lines = []
        lines.append(f"当前页摘要: {page_summary or 'N/A'}")
        lines.append("候选交互列表 (index, type, text, selector, target_url):")
        for idx, inter in enumerate(interactions):
            lines.append(
                f"[{idx}] type={inter.get('action_type')} text='{inter.get('description')}' selector='{inter.get('selector')}' target_url='{inter.get('target_url')}'"
            )
        lines.append(
            f"请输出 JSON，字段 selection=[{{category: 字符串, indexes: [int, ...]}}]；每个 category 的 indexes 数量 <= {max_per_category}，总返回数 <= {per_page}。"
        )
        lines.append("请确保 JSON 可被机器解析，不要额外解释。")
        user = {"role": "user", "content": [{"type": "text", "text": "\n".join(lines)}]}
        return [sys, user]


class ActionSelectionPromptBuilder(BasePromptBuilder):
    """
    Build messages for selecting next actions from candidates.
    """

    def system_message(self) -> str:
        if self.system_override:
            return self.system_override
        return dedent(
            """\
            You are an expert web exploration planner. Your goal is to expand coverage and discover new states.
            You MUST choose from the provided candidate list only.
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
    ) -> List[Dict[str, Any]]:
        sys = {"role": "system", "content": [{"type": "text", "text": self.system_message()}]}
        lines = []
        lines.append(f"Current URL: {page_url}")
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
