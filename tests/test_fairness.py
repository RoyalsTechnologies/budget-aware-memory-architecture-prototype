"""The agent loop treats every architecture in the comparison set identically.

In strict comparison mode only the memory architecture may differ: what the
model is told about the task, how tool results are shown, the step prompt,
the rules, the sampling settings, token accounting and scoring must be the
same for BA-HAM and every baseline. Each test fails if the loop gives one
architecture something another does not get.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from baham.agents.base import SYSTEM_PROMPT, RealMemoryAgent
from baham.agents.forex import _score_forex_answer
from baham.coding_evaluation import PAPER_COMPARISON_ARCHITECTURES

try:  # unittest discover -s tests
    from test_adaptive_rag_paper import GOAL, FakeChat, live_tools
except ImportError:  # python -m unittest tests.test_fairness
    from tests.test_adaptive_rag_paper import GOAL, FakeChat, live_tools

ARCHS = [a.value for a in PAPER_COMPARISON_ARCHITECTURES]


def make(arch: str, **kw) -> RealMemoryAgent:
    return RealMemoryAgent(
        GOAL,
        live_tools(),
        architecture=arch,
        budget_regime="balanced",
        max_steps=6,
        horizon_floor=4,
        strict_comparison=True,
        baseline_options={},
        **kw,
    )


class AgentLoopFairnessTest(unittest.TestCase):
    def setUp(self) -> None:
        with patch("warnings.warn"):  # APC warns that its cache is ephemeral
            self.agents = {arch: make(arch) for arch in ARCHS}

    def test_comparison_set_is_ba_ham_and_the_three_baselines(self):
        self.assertEqual(
            set(ARCHS),
            {"baham", "budgeted_retrieval", "hiagent_paper", "apc_paper"},
        )

    def test_everyone_runs_strict_with_identical_settings(self):
        for arch, agent in self.agents.items():
            self.assertTrue(agent.strict_comparison, arch)
            self.assertFalse(agent.harness_steering, arch)
            self.assertFalse(agent.policy_rule_assist, arch)
        for attr in ("temperature", "max_steps", "horizon_floor", "model", "goal"):
            values = {getattr(a, attr) for a in self.agents.values()}
            self.assertEqual(len(values), 1, attr)

    def test_goal_message_is_identical_and_names_no_architecture(self):
        goals = {a.value: ag._initial_messages()[1]["content"] for a, ag in zip(
            PAPER_COMPARISON_ARCHITECTURES, self.agents.values()
        )}
        self.assertEqual(len(set(goals.values())), 1)
        text = next(iter(goals.values()))
        for arch in ARCHS:
            self.assertNotIn(arch, text)
        self.assertNotIn("Architecture memory", text)

    def test_system_prompt_differs_only_by_the_architectures_own_addendum(self):
        for arch, agent in self.agents.items():
            self.assertTrue(agent.system_prompt.startswith(SYSTEM_PROMPT.rstrip()), arch)
            if agent.paper_policy is None:
                self.assertEqual(agent.system_prompt, SYSTEM_PROMPT, arch)

    def test_tool_results_are_shown_identically(self):
        raw = json.dumps(
            {"account": {"balance": "100901.98", "currency": "USD"}}, indent=2
        )
        shown = {
            arch: agent._prompt_observation("account_summary", raw)
            for arch, agent in self.agents.items()
        }
        self.assertEqual(len(set(shown.values())), 1, shown)
        self.assertEqual(next(iter(shown.values())), raw)

    def test_horizon_refusal_is_identical(self):
        texts = {
            arch: agent._horizon_floor_blocker(2, [])
            for arch, agent in self.agents.items()
        }
        self.assertEqual(len(set(texts.values())), 1)
        self.assertNotIn("standing rule", next(iter(texts.values())))

    def test_no_architecture_gets_loop_nudges(self):
        for arch, agent in self.agents.items():
            self.assertFalse(agent._baham_should_nudge_finish(), arch)
            self.assertFalse(agent._baham_should_hard_stop(99), arch)
            self.assertEqual(agent._pair_progress_line([]), "", arch)

    def test_scoring_does_not_depend_on_architecture(self):
        answer = "Balance 100901.98 USD, HOLD."
        checks = ["balance", "HOLD"]
        scores = {
            arch: _score_forex_answer(answer, checks, strict=agent.strict_comparison)
            for arch, agent in self.agents.items()
        }
        self.assertEqual(len(set(scores.values())), 1)


class EpisodeFairnessTest(unittest.TestCase):
    """Run real episodes: every architecture's own answer is scored, and every
    LLM call, auxiliary ones included, is counted in its token cost."""

    SCRIPT = [
        json.dumps({"thought": "t", "subgoal": "Read account", "action": "account_summary", "args": {}}),
        json.dumps({"thought": "t", "action": "get_prices", "args": {"instruments": "EUR_USD"}}),
        json.dumps({"thought": "t", "action": "finish", "args": {}, "final_answer": "HOLD"}),
    ]

    def run_episode(self, arch: str):
        agent = make(arch)
        chat = FakeChat(self.SCRIPT * 4)
        with patch("baham.agents.base.call_chat", side_effect=chat), patch(
            "warnings.warn"
        ):
            result = agent.run("forex", orchestrator="langgraph")
        return agent, result

    def test_token_cost_includes_every_call(self):
        for arch in ("baham", "budgeted_retrieval", "hiagent_paper"):
            agent, result = self.run_episode(arch)
            self.assertEqual(agent.token_cost, sum(agent.token_breakdown.values()), arch)
            self.assertEqual(result.token_cost, agent.token_cost, arch)

    def test_answer_is_the_models_own(self):
        for arch in ("baham", "budgeted_retrieval", "hiagent_paper"):
            _agent, result = self.run_episode(arch)
            if result.success:
                self.assertEqual(result.final_answer, "HOLD", arch)
            else:
                self.assertEqual(result.final_answer, "", arch)


if __name__ == "__main__":
    unittest.main()


class BahamContextWindowTest(unittest.TestCase):
    """BA-HAM's specified context policy, and its full-transcript ablation."""

    SCRIPT = [
        json.dumps({"thought": "t", "action": "account_summary", "args": {}}),
        json.dumps({"thought": "t", "action": "get_prices", "args": {"instruments": "EUR_USD"}}),
        json.dumps({"thought": "t", "action": "get_rsi", "args": {"instrument": "EUR_USD"}}),
        json.dumps({"thought": "t", "action": "finish", "args": {}, "final_answer": "HOLD"}),
    ]

    def contexts(self, window: bool):
        agent = make("baham", baham_context_window=window)
        chat = FakeChat(self.SCRIPT)
        with patch("baham.agents.base.call_chat", side_effect=chat):
            agent.run("forex", orchestrator="langgraph")
        return chat.agent_calls

    def test_window_is_system_goal_latest_result_and_step(self):
        last = self.contexts(True)[-1]
        self.assertEqual(len(last), 4)
        self.assertEqual(last[0]["role"], "system")
        self.assertIn("Goal:\n", last[1]["content"])
        self.assertTrue(last[2]["content"].startswith("Tool `get_rsi` result:"))
        self.assertTrue(last[3]["content"].startswith("Step 4/6"))

    def test_ablation_gives_the_full_transcript(self):
        last = self.contexts(False)[-1]
        self.assertGreater(len(last), 4)
        self.assertTrue(any("Tool `account_summary` result:" in m["content"] for m in last))


class ProtocolLineAndBahamMemoryTest(unittest.TestCase):
    """The report-window line is shared; the action ledger is BA-HAM memory."""

    def test_every_architecture_gets_the_same_step_header(self):
        with patch("warnings.warn"):
            agents = {arch: make(arch) for arch in ARCHS}
        headers = {
            arch: agent._step_user_turn(5, "").split("\n", 1)[0]
            for arch, agent in agents.items()
        }
        self.assertEqual(len(set(headers.values())), 1, headers)
        self.assertEqual(
            next(iter(headers.values())),
            "Step 5/6 (the final report is accepted from step 4)",
        )

    def test_ledger_lists_own_actions_without_instructions(self):
        agent = make("baham")
        agent._store_observation(1, 'Tool account_summary args={} result=balance=1')
        agent._store_observation(2, 'Tool get_prices args={"instruments": "AUD_USD"} result=x')
        agent._store_observation(3, 'Tool account_summary args={} result=balance=1')
        ledger = agent._baham_action_ledger_text()
        self.assertTrue(ledger.startswith("Memory, actions so far:"))
        self.assertIn("account_summary @ step 1,3", ledger)
        self.assertIn('get_prices {"instruments": "AUD_USD"} @ step 2', ledger)
        for advice in ("Do not", "should", "Pick", "finish"):
            self.assertNotIn(advice, ledger)
        turn = agent._step_user_turn(4, "")
        self.assertIn(ledger, turn)

    def test_ledger_is_baham_only(self):
        with patch("warnings.warn"):
            br = make("budgeted_retrieval")
        br._store_observation(1, "Tool account_summary args={} result=balance=1")
        self.assertNotIn("actions so far", br._step_user_turn(2, ""))

    def test_fact_index_requested_from_the_report_window(self):
        agent = make("baham")  # horizon_floor=4, max_steps=6
        self.assertNotIn("recall earlier evidence", agent._memory_query(2))
        self.assertIn("recall earlier evidence", agent._memory_query(3))
        self.assertIn("recall earlier evidence", agent._memory_query(4))
