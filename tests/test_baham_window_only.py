import json
import unittest
from unittest.mock import patch

try:  # unittest discover -s tests
    from test_adaptive_rag_paper import FakeChat
    from test_fairness import make
except ImportError:  # python -m unittest tests.test_baham_window_only
    from tests.test_adaptive_rag_paper import FakeChat
    from tests.test_fairness import make

SCRIPT = [
    json.dumps({"thought": "t", "action": "account_summary", "args": {}}),
    json.dumps(
        {"thought": "t", "action": "get_prices", "args": {"instruments": "EUR_USD"}}
    ),
    json.dumps(
        {"thought": "t", "action": "get_rsi", "args": {"instrument": "EUR_USD"}}
    ),
    json.dumps(
        {"thought": "t", "action": "finish", "args": {}, "final_answer": "HOLD"}
    ),
]


def step_turns(memory_pack: bool) -> list[str]:
    agent = make("baham", baham_memory_pack=memory_pack)
    chat = FakeChat(SCRIPT * 2)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        agent.run("forex", orchestrator="langgraph")
    return [call[-1]["content"] for call in chat.agent_calls]


class WindowOnlyControlTest(unittest.TestCase):
    def test_default_sends_memory(self):
        self.assertTrue(any("Memory, actions so far" in t for t in step_turns(True)))

    def test_window_only_sends_no_memory(self):
        turns = step_turns(False)
        self.assertTrue(turns)
        for turn in turns:
            self.assertNotIn("Retrieved memory", turn)
            self.assertNotIn("Memory, actions so far", turn)
            self.assertTrue(turn.startswith("Step "))


if __name__ == "__main__":
    unittest.main()
