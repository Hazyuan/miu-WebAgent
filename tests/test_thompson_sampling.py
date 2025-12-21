import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from webtraverse.pipeline.explorer import ReplayTreeExplorer  # noqa: E402


class _DummyDriver:
    def reset(self, url):
        raise NotImplementedError

    def restore(self, url, storage_state=None):
        raise NotImplementedError

    def act(self, interaction, text_value=None):
        raise NotImplementedError

    def close(self):
        pass


class _DummyPolicy:
    def rank(self, page_summary, interactions, page_url=None, selection_context=None):
        return interactions


class ThompsonSamplingTest(unittest.TestCase):
    def setUp(self):
        self.explorer = ReplayTreeExplorer(driver=_DummyDriver(), policy=_DummyPolicy())

    def test_select_node_prefers_higher_sample(self):
        self.explorer.bandit_params = {1: {"alpha": 2.0, "beta": 1.0}, 2: {"alpha": 1.0, "beta": 3.0}}
        samples = {1: 0.1, 2: 0.9}

        with patch.object(self.explorer, "_sample_bandit", side_effect=lambda nid: samples[nid]):
            choice = self.explorer._select_node_thompson({1, 2})

        self.assertEqual(choice, 2)

    def test_update_bandit_accumulates_rewards(self):
        node_id = 7
        self.explorer._update_bandit(node_id, successes=2, failures=3)
        self.assertEqual(self.explorer.bandit_params[node_id]["alpha"], 3.0)
        self.assertEqual(self.explorer.bandit_params[node_id]["beta"], 4.0)


if __name__ == "__main__":
    unittest.main()
