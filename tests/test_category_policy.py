import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from outward_tree_explorer.policy import CategoryLLMPolicy  # noqa: E402
from outward_tree_explorer.elements import Interaction  # noqa: E402


class _DummyMessage:
    def __init__(self, content: str):
        self.content = content


class _DummyChoice:
    def __init__(self, content: str):
        self.message = _DummyMessage(content)


class _DummyResponse:
    def __init__(self, content: str):
        self.choices = [_DummyChoice(content)]


class _DummyCompletions:
    def __init__(self, content: str):
        self._content = content

    def create(self, **kwargs):
        return _DummyResponse(self._content)


class _DummyChat:
    def __init__(self, content: str):
        self.completions = _DummyCompletions(content)


class _DummyClient:
    def __init__(self, content: str):
        self.chat = _DummyChat(content)


class CategoryLLMPolicyTest(unittest.TestCase):
    def test_category_limit_and_order(self):
        interactions = [
            Interaction(action_type="click", selector=f"sel-{i}", description=f"item-{i}", target_url=f"http://ex/{i}")
            for i in range(5)
        ]
        # 模拟 LLM 返回，第一类超过 max_per_category=2，期望截断到前两个
        resp_content = json.dumps(
            {
                "selection": [
                    {"category": "商品", "indexes": [0, 1, 2]},
                    {"category": "导航", "indexes": [3]},
                ]
            }
        )
        dummy_client = _DummyClient(resp_content)
        policy = CategoryLLMPolicy(per_page=3, max_per_category=2, openai_client=dummy_client)

        ranked = policy.rank(page_summary="demo", interactions=interactions)
        self.assertEqual(len(ranked), 3)
        self.assertEqual([r.selector for r in ranked], ["sel-0", "sel-1", "sel-3"])


if __name__ == "__main__":
    unittest.main()
