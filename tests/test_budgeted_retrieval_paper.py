"""Paper-faithful Budgeted Retrieval: RAG (Lewis et al., 2020) under the token budget.

RAG §2.1 retrieves the top-k passages for every input and conditions the
generator on the input and those passages only. Each test fails if that stops
being true. Live-format raw JSON observations; a fake LLM drives a real
``RealMemoryAgent(architecture="budgeted_retrieval")`` through LangGraph.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent
from baham.baselines.adaptive_rag import BudgetedRetrievalPolicy, RetrievalMemoryPolicy
from baham.budgets import get_budget
from baham.costing import count_tokens

try:  # unittest discover -s tests
    from test_adaptive_rag_paper import GOAL, SCRIPT, FakeChat, live_tools
except ImportError:  # python -m unittest tests.test_budgeted_retrieval_paper
    from tests.test_adaptive_rag_paper import GOAL, SCRIPT, FakeChat, live_tools


def run_br(*, regime="balanced", script=SCRIPT, big=False, max_steps=8):
    agent = RealMemoryAgent(
        GOAL,
        live_tools(big=big),
        architecture="budgeted_retrieval",
        budget_regime=regime,
        max_steps=max_steps,
        strict_comparison=True,
    )
    chat = FakeChat(script)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        result = agent.run("forex", orchestrator="langgraph")
    return agent, chat, result


class BudgetedRetrievalTest(unittest.TestCase):
    def test_policy_is_rag_on_the_shared_retrieval_store(self):
        agent, _, _ = run_br()
        policy = agent.paper_policy
        self.assertIsInstance(policy, BudgetedRetrievalPolicy)
        self.assertIsInstance(policy, RetrievalMemoryPolicy)
        self.assertFalse(hasattr(policy, "classifier"))

    def test_retrieves_on_every_step_without_routing_or_reasoning(self):
        agent, chat, result = run_br()
        policy = agent.paper_policy
        self.assertEqual(result.logs[-1].action, "finish")
        self.assertEqual(len(policy.traces), len(chat.agent_calls))
        for t in policy.traces:
            self.assertEqual(t.route, "B")
            self.assertEqual(t.reasoning_calls, 0)
            if t.step <= 2:
                # Step 1: nothing observed; step 2: the only document is the
                # latest observation, already in context verbatim.
                self.assertTrue(t.empty_corpus)
                continue
            self.assertFalse(t.empty_corpus)
            self.assertEqual(t.iterations, 1)
            self.assertTrue(t.doc_ids, t)
        self.assertEqual(chat.reasoning_calls, [])
        self.assertFalse(
            [k for k in agent.token_breakdown if not k.startswith("agent:")]
        )
        meta = policy.metadata()
        self.assertEqual(meta["policy"], "budgeted_retrieval")
        self.assertEqual(meta["retrievals"], len(policy.traces) - 2)
        self.assertEqual(
            meta["docs_retrieved"], sum(row["docs"] for row in meta["steps"])
        )
        for ctx in chat.agent_calls[2:]:
            self.assertIn("Retrieved memory:", ctx[-1]["content"])

    def test_respects_k_and_token_cap(self):
        for regime in ("strict", "balanced", "generous"):
            budget = get_budget(regime)
            agent, chat, _ = run_br(regime=regime, big=True)
            for t in agent.paper_policy.traces:
                self.assertLessEqual(len(t.doc_ids), budget.max_retrievals_per_step)
                self.assertLessEqual(t.memory_tokens, budget.max_context_tokens)
            for ctx in chat.agent_calls:
                turn = ctx[-1]["content"]
                if "Retrieved memory:" in turn:
                    block = turn.split("Retrieved memory:\n", 1)[1].split("\n\n")[0]
                    self.assertLessEqual(count_tokens(block), budget.max_context_tokens)

    def test_dedups_exact_repeats(self):
        script = [SCRIPT[0], SCRIPT[1], SCRIPT[1], SCRIPT[3], SCRIPT[4]]
        agent, _, _ = run_br(script=script, regime="generous")
        policy = agent.paper_policy
        self.assertEqual(policy.duplicates_skipped, 1)
        self.assertEqual(len(policy.records), 3)
        self.assertEqual(len(policy.index), len(policy.passages))
        for t in policy.traces:
            self.assertEqual(len(t.doc_ids), len(set(t.doc_ids)))

    def test_context_holds_no_transcript(self):
        _, chat, _ = run_br()
        for n, ctx in enumerate(chat.agent_calls, 1):
            self.assertLessEqual(len(ctx), 4)
            self.assertNotIn("assistant", [m["role"] for m in ctx])
            self.assertTrue(ctx[-1]["content"].startswith(f"Step {n}/"))
            self.assertEqual(sum(m["content"].startswith("Step ") for m in ctx), 1)
            if n > 1:
                self.assertTrue(ctx[2]["content"].startswith("Tool `"))
        self.assertNotIn(
            "Tool `account_summary` result", json.dumps(chat.agent_calls[4])
        )


if __name__ == "__main__":
    unittest.main()
