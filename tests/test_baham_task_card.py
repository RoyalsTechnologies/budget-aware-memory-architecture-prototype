import json
import unittest
from unittest.mock import patch

try:  # unittest discover -s tests
    from test_fairness import make
    from test_adaptive_rag_paper import FakeChat
except ImportError:  # python -m unittest tests.test_baham_task_card
    from tests.test_fairness import make
    from tests.test_adaptive_rag_paper import FakeChat

SCRIPT = [
    json.dumps({"thought": "t", "action": "account_summary", "args": {}}),
    json.dumps(
        {"thought": "t", "action": "get_prices", "args": {"instruments": "EUR_USD"}}
    ),
    json.dumps(
        {"thought": "t", "action": "finish", "args": {}, "final_answer": "HOLD"}
    ),
]


def contexts(card: bool):
    agent = make("baham", baham_task_card=card)
    chat = FakeChat(SCRIPT * 3)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        agent.run("forex", orchestrator="langgraph")
    return agent, chat.agent_calls


class BahamTaskCardTest(unittest.TestCase):
    def test_off_by_default_keeps_the_full_goal_message(self):
        _agent, calls = contexts(False)
        self.assertIn("Available tools:", calls[-1][1]["content"])

    def test_step_one_sees_the_full_catalogue(self):
        _agent, calls = contexts(True)
        self.assertIn("Available tools:", calls[0][1]["content"])

    def test_later_steps_carry_goal_and_task_tools_only(self):
        agent, calls = contexts(True)
        card = calls[-1][1]["content"]
        self.assertIn(agent.goal, card)
        self.assertNotIn("Available tools:", card)
        used_or_named = set(agent._baham_task_tools())
        self.assertIn("account_summary", used_or_named)
        for name in agent.tools:
            if name not in used_or_named:
                self.assertNotIn(f"- {name}(", card)
                self.assertIn(name, card.split("Other tools", 1)[1])
        self.assertLess(len(card), len(calls[0][1]["content"]))

    def test_card_is_baham_only(self):
        for arch in ("budgeted_retrieval", "hiagent_paper"):
            agent = make(arch, baham_task_card=True)
            msgs = agent._initial_messages() + [
                {"role": "assistant", "content": "{}"},
                {"role": "user", "content": "Tool `x` result:"},
                {"role": "user", "content": "Step 2/6"},
            ]
            self.assertEqual(agent._messages_for_llm(msgs), msgs, arch)


if __name__ == "__main__":
    unittest.main()
