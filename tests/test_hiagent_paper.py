"""Paper-faithful HiAgent (``hiagent_paper``) through the live LangGraph loop.

Each test drives a real ``RealMemoryAgent`` with a scripted fake LLM and fake
MT5-style tools that return raw JSON, exactly as the live broker tools do
(never the store simulator's "Evidence observed:" format, which hid the legacy
defects; docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md). Each mechanism test
fails if the mechanism stops operating.
"""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, ToolSpec
from baham.baselines.hiagent import SUMMARIZER_ROLE, HiAgentPolicy
from baham.models import Architecture

MODEL = "fake-model"
SUMMARY_MARK = "You are an advanced AI system tasked with summarizing"

ACCOUNT_JSON = (
    '{"balance": 100012.74, "currency": "USD", "equity": 100020.11, '
    '"openTradeCount": 1}'
)
TRADES_JSON = (
    '{"trades": [{"id": "T-4471", "instrument": "USD_JPY", '
    '"currentUnits": "-1000", "unrealizedPL": "-3.12"}]}'
)
RSI_JSON = '{"instrument": "EUR_USD", "granularity": "H1", "period": 14, "rsi": 61.37}'

SUMMARIES = {
    "Record the account state": (
        "Account balance 100012.74 USD, equity 100020.11, one open trade "
        "T-4471 short USD_JPY 1000 units. Subgoal is met."
    ),
    "Measure EUR_USD momentum": (
        "EUR_USD H1 RSI(14) is 61.37; EUR_USD quotes 1.08412/1.08425. "
        "Subgoal is met."
    ),
}


def _mt5_tools() -> dict[str, ToolSpec]:
    def prices(args: dict) -> str:
        inst = str(args.get("instrument", "EUR_USD"))
        bid, ask = (1.08412, 1.08425) if inst == "EUR_USD" else (1.26511, 1.26530)
        return json.dumps(
            {"prices": [{"instrument": inst, "bid": bid, "ask": ask}]}
        )

    return {
        "account_summary": ToolSpec(
            "account_summary", "account balance", {}, lambda _a: ACCOUNT_JSON
        ),
        "open_trades": ToolSpec(
            "open_trades", "open trades", {}, lambda _a: TRADES_JSON
        ),
        "get_rsi": ToolSpec("get_rsi", "RSI", {}, lambda _a: RSI_JSON),
        "get_prices": ToolSpec("get_prices", "quotes", {}, prices),
    }


class FakeLLM:
    """Scripted agent turns; summariser calls answered from ``SUMMARIES``."""

    def __init__(self, turns: list[dict[str, Any]]):
        self.turns = list(turns)
        self.agent_contexts: list[list[dict[str, str]]] = []
        self.summaries_before_call: list[int] = []
        self.summary_prompts: list[str] = []

    def __call__(self, messages, model=None, temperature=0, timeout=None):
        first = messages[0]["content"]
        if SUMMARY_MARK in first:
            self.summary_prompts.append(first)
            subgoal = first.rsplit("##Subgoal:\n", 1)[1].split("\n###Output:")[0]
            return {
                "content": SUMMARIES.get(subgoal.strip(), ""),
                "usage": {"total_tokens": 7},
                "latency_ms": 1,
            }
        self.agent_contexts.append([dict(m) for m in messages])
        self.summaries_before_call.append(len(self.summary_prompts))
        turn = self.turns.pop(0)
        return {
            "content": json.dumps(turn),
            "usage": {"total_tokens": 10},
            "latency_ms": 1,
        }


def _text(context: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in context)


def _run(
    turns: list[dict[str, Any]], *, max_steps: int = 10, horizon_floor: int = 0
) -> tuple[RealMemoryAgent, Any, FakeLLM]:
    agent = RealMemoryAgent(
        "Audit the demo portfolio and report the account balance and EUR_USD "
        "momentum.",
        _mt5_tools(),
        architecture=Architecture.HIAGENT_PAPER,
        model=MODEL,
        max_steps=max_steps,
        horizon_floor=horizon_floor,
    )
    fake = FakeLLM(turns)
    with patch("baham.agents.base.call_chat", side_effect=fake):
        result = agent.run("forex", orchestrator="langgraph")
    return agent, result, fake


MAIN_TURNS: list[dict[str, Any]] = [
    {
        "thought": "start with the account",
        "subgoal": "Record the account state",
        "action": "account_summary",
        "args": {},
    },
    {
        # The thought changes; the subgoal does not -> no boundary.
        "thought": "now look at the open trades",
        "subgoal": "Record the account state",
        "action": "open_trades",
        "args": {},
    },
    {
        # The thought is unchanged; the subgoal changes -> boundary.
        "thought": "now look at the open trades",
        "subgoal": "Measure EUR_USD momentum",
        "action": "get_rsi",
        "args": {"instrument": "EUR_USD", "granularity": "H1", "period": 14},
    },
    {
        "thought": "I need the exact trade id",
        "subgoal": "Measure EUR_USD momentum",
        "action": "retrieve",
        "args": {"subgoal_id": 1},
    },
    {
        "thought": "quotes",
        "subgoal": "Measure EUR_USD momentum",
        "action": "get_prices",
        "args": {"instrument": "EUR_USD"},
    },
    {
        "thought": "quotes",
        "subgoal": "Confirm GBP_USD quotes",
        "action": "get_prices",
        "args": {"instrument": "GBP_USD"},
    },
    {
        "thought": "done",
        "subgoal": "Write the report",
        "action": "finish",
        "args": {},
        "final_answer": "Balance 100012.74 USD; EUR_USD RSI 61.37.",
    },
]


class HiAgentPaperLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent, cls.result, cls.fake = _run(MAIN_TURNS)
        cls.ctx = cls.fake.agent_contexts  # ctx[i] is the context of step i + 1

    def test_runs_through_langgraph_with_the_policy(self) -> None:
        self.assertIsInstance(self.agent.paper_policy, HiAgentPolicy)
        self.assertEqual(len(self.ctx), 7)
        self.assertEqual(self.result.final_answer.split("\n")[0][:7], "Balance")
        self.assertIn('"subgoal_id"', self.ctx[0][0]["content"])  # App. B.2 note

    def test_d_boundary_follows_subgoal_field_not_thought(self) -> None:
        # Step 3's context: subgoal 1 is still current although the thought
        # changed at step 2, so both of its raw pairs are present and no
        # summary has been made.
        step3 = _text(self.ctx[2])
        self.assertEqual(self.fake.summaries_before_call[2], 0)
        self.assertIn('"openTradeCount": 1', step3)
        self.assertIn('"currentUnits": "-1000"', step3)
        self.assertIn("1 Subgoal: Record the account state", step3)
        self.assertNotIn("2 Subgoal:", step3)
        # Step 3 kept the thought but changed the subgoal: a boundary.
        self.assertEqual(self.fake.summaries_before_call[3], 1)
        trace = self.agent.paper_policy.metadata()["subgoal_trace"]
        self.assertEqual(trace[0]["subgoal"], "Record the account state")
        self.assertEqual(trace[0]["pairs"], 2)

    def test_a_completed_subgoal_is_replaced_by_its_summary(self) -> None:
        step4 = _text(self.ctx[3])
        self.assertNotIn('"openTradeCount"', step4)
        self.assertNotIn('"currentUnits"', step4)
        self.assertNotIn('"balance": 100012.74', step4)
        self.assertIn(
            "1 Subgoal: Record the account state\nObservation: "
            + SUMMARIES["Record the account state"],
            step4,
        )
        # The current subgoal keeps its full pairs.
        self.assertIn("2 Subgoal: Measure EUR_USD momentum", step4)
        self.assertIn('"rsi": 61.37', step4)
        # No transcript: the model's past JSON turns/thoughts are not replayed.
        self.assertNotIn("start with the account", step4)
        self.assertFalse(any(m["role"] == "assistant" for m in self.ctx[3]))

    def test_context_layout_is_system_goal_memory_step_prompt(self) -> None:
        step4 = self.ctx[3]
        self.assertEqual(step4[0]["role"], "system")
        self.assertIn("Goal:\n", step4[1]["content"])
        self.assertTrue(step4[2]["content"].startswith("1 Subgoal:"))
        self.assertTrue(step4[-1]["content"].startswith("Step 4/10"))
        self.assertEqual(len(step4), 4)
        # Step 1: no subgoal yet -> system, goal, step prompt only.
        self.assertEqual(len(self.ctx[0]), 3)
        self.assertTrue(self.ctx[0][-1]["content"].startswith("Step 1/10"))

    def test_b_summary_is_a_charged_llm_call(self) -> None:
        self.assertEqual(len(self.fake.summary_prompts), 2)
        breakdown = self.agent.token_breakdown
        self.assertEqual(breakdown[f"{SUMMARIZER_ROLE}:{MODEL}"], 14)
        self.assertEqual(breakdown[f"agent:{MODEL}"], 70)
        self.assertEqual(self.agent.token_cost, 84)
        self.assertEqual(self.result.token_cost, 84)

    def test_c_retrieve_puts_raw_pairs_at_subgoal_position_until_next_subgoal(
        self,
    ) -> None:
        """§3.1 m'_t: subgoal q's raw pairs replace s_q at position q."""
        meta = self.agent.paper_policy.metadata()
        self.assertEqual(meta["retrieve_calls"], 1)
        self.assertEqual(meta["retrieve_errors"], 0)
        retrieve_log = [log for log in self.result.logs if log.action == "retrieve"]
        self.assertEqual(len(retrieve_log), 1)
        self.assertIn("Trajectory of Subgoal 1 is retrieved", retrieve_log[0].observation)
        for i in (4, 5):  # steps 5 and 6: still subgoal 2 at call time
            memory = self.ctx[i][2]["content"]
            first, _, rest = memory.partition("2 Subgoal:")
            # Subgoal 1's block holds its raw pairs, not its summary ...
            self.assertTrue(first.startswith("1 Subgoal: Record the account state"))
            self.assertIn('"balance": 100012.74', first)
            self.assertIn('"currentUnits": "-1000"', first)
            self.assertNotIn(SUMMARIES["Record the account state"], first)
            # ... and they are not duplicated inside the current subgoal.
            self.assertNotIn('"currentUnits"', rest)
        # Step 7: subgoal 3 began at step 6, so subgoal 2 (and the trajectory
        # it retrieved) is now only its summary.
        step7 = _text(self.ctx[6])
        self.assertNotIn('"currentUnits"', step7)
        self.assertNotIn('"rsi": 61.37', step7)
        self.assertIn(SUMMARIES["Measure EUR_USD momentum"], step7)
        self.assertIn('"instrument": "GBP_USD"', step7)

    def test_e_summary_has_observation_content_from_raw_pairs(self) -> None:
        prompt = self.fake.summary_prompts[0]
        self.assertIn("##Subgoal:\nRecord the account state", prompt)
        self.assertIn(ACCOUNT_JSON, prompt)
        self.assertIn(TRADES_JSON, prompt)
        self.assertIn("Determine whether the subgoal has been met.", prompt)
        trace = self.agent.paper_policy.metadata()["subgoal_trace"]
        self.assertTrue(trace[0]["summary"])
        self.assertIn("100012.74", trace[0]["summary"])
        self.assertIn("T-4471", trace[0]["summary"])

    def test_open_subgoal_at_finish_is_not_summarised(self) -> None:
        meta = self.agent.paper_policy.metadata()
        self.assertEqual(meta["subgoals"], 4)
        self.assertEqual(meta["summaries_made"], 2)
        self.assertIsNone(meta["subgoal_trace"][-1]["summary"])
        self.assertIsNone(meta["subgoal_trace"][2]["summary"])


class HiAgentPaperEdgeTest(unittest.TestCase):
    def test_first_steps_without_a_subgoal_still_work(self) -> None:
        agent, _result, fake = _run(
            [
                {"thought": "account", "action": "account_summary", "args": {}},
                {
                    "thought": "trades",
                    "subgoal": "Record the account state",
                    "action": "open_trades",
                    "args": {},
                },
                {
                    "thought": "done",
                    "subgoal": "Record the account state",
                    "action": "finish",
                    "args": {},
                    "final_answer": "Balance 100012.74 USD.",
                },
            ]
        )
        self.assertEqual(len(fake.agent_contexts[0]), 3)
        step2 = _text(fake.agent_contexts[1])
        self.assertIn("1 Subgoal: (not stated)", step2)
        self.assertIn('"balance": 100012.74', step2)
        step3 = _text(fake.agent_contexts[2])
        self.assertIn("1 Subgoal: Record the account state", step3)
        self.assertIn('"balance": 100012.74', step3)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["subgoals"], 1)
        self.assertEqual(meta["unstated_subgoal_steps"], 1)
        self.assertEqual(fake.summary_prompts, [])

    def test_retrieve_of_unknown_subgoal_is_a_clear_error(self) -> None:
        agent, _result, fake = _run(
            [
                {
                    "thought": "x",
                    "subgoal": "Record the account state",
                    "action": "retrieve",
                    "args": {"subgoal_id": 5},
                },
                {
                    "thought": "x",
                    "subgoal": "Record the account state",
                    "action": "finish",
                    "args": {},
                    "final_answer": "n/a",
                },
            ]
        )
        step2 = _text(fake.agent_contexts[1])
        self.assertIn("retrieve error: subgoal 5 is not a completed subgoal", step2)
        self.assertEqual(agent.paper_policy.metadata()["retrieve_errors"], 1)

    def test_refused_finish_is_kept_as_an_observation(self) -> None:
        finish = {
            "thought": "done",
            "subgoal": "Record the account state",
            "action": "finish",
            "args": {},
            "final_answer": "Balance 100012.74 USD.",
        }
        account = dict(finish, action="account_summary", final_answer="")
        agent, result, fake = _run(
            [account, finish, finish], max_steps=6, horizon_floor=3
        )
        step3 = _text(fake.agent_contexts[2])
        self.assertIn("Action: finish\nObservation: Sustained monitoring phase", step3)
        self.assertIn('"balance": 100012.74', step3)
        self.assertEqual(agent.paper_policy.metadata()["harness_feedback_pairs"], 1)
        self.assertTrue(result.final_answer.startswith("Balance"))


if __name__ == "__main__":
    unittest.main()
