"""Paper-faithful Adaptive-RAG (Jeong et al., NAACL 2024): mechanisms that must operate.

Each test fails if the mechanism it names stops working. Observations are in
the LIVE format (raw ``json.dumps(..., indent=2)`` tool payloads, as
``agents/forex.py`` returns them), and a fake LLM drives a real
``RealMemoryAgent(architecture="adaptive_rag")`` through the LangGraph loop.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, ToolSpec
from baham.baselines.adaptive_rag import (
    REASONING_ROLE,
    AdaptiveRAGPolicy,
    BM25Index,
    first_sentence,
    pack_documents,
    sentence_terminates,
)
from baham.baselines.adaptive_rag_classifier import (
    DEFAULT_PATH,
    LABELS,
    QueryComplexityClassifier,
    build_label,
    examples_from_task,
)
from baham.budgets import get_budget
from baham.costing import count_tokens
from baham.models import Task, TaskStep

GOAL = (
    "Portfolio review. Check the account, then EUR_USD and GBP_USD prices and "
    "the EUR_USD RSI, then finish with a short report."
)


def live_tools(big: bool = False) -> dict[str, ToolSpec]:
    """Fake forex tools returning live-format raw JSON payloads."""

    def account_summary(_args: dict) -> str:
        payload = {
            "account": {
                "id": "101-004-1234567-001",
                "balance": "100901.98",
                "currency": "USD",
                "openTradeCount": 0,
                "marginAvailable": "100901.98",
            }
        }
        if big:
            payload["account"]["history"] = [
                {"ts": f"2026-10-{(i % 28) + 1:02d}", "pl": round(i * 0.37, 2)}
                for i in range(120)
            ]
        return json.dumps(payload, indent=2)[:6000]

    def get_prices(args: dict) -> str:
        inst = str(args.get("instruments") or "EUR_USD")
        bid = {"EUR_USD": "1.08412", "GBP_USD": "1.27118"}.get(inst, "1.00000")
        return json.dumps(
            {
                "prices": [
                    {
                        "instrument": inst,
                        "bids": [{"price": bid}],
                        "asks": [{"price": bid[:-1] + "9"}],
                        "tradeable": True,
                    }
                ]
            },
            indent=2,
        )[:6000]

    def get_rsi(args: dict) -> str:
        inst = str(args.get("instrument") or "EUR_USD")
        return json.dumps(
            {
                "instrument": inst,
                "granularity": "H1",
                "period": 14,
                "rsi": 41.27,
                "signal": "neutral",
            },
            indent=2,
        )

    return {
        "account_summary": ToolSpec("account_summary", "account", {}, account_summary),
        "get_prices": ToolSpec("get_prices", "prices", {}, get_prices),
        "get_rsi": ToolSpec("get_rsi", "rsi", {}, get_rsi),
    }


SCRIPT = [
    '{"thought":"account","action":"account_summary","args":{}}',
    '{"thought":"eur","action":"get_prices","args":{"instruments":"EUR_USD"}}',
    '{"thought":"gbp","action":"get_prices","args":{"instruments":"GBP_USD"}}',
    '{"thought":"rsi","action":"get_rsi","args":{"instrument":"EUR_USD"}}',
    '{"thought":"done","action":"finish","args":{},"final_answer":'
    '"Balance 100901.98 USD; EUR_USD 1.08412; GBP_USD 1.27118; RSI 41.27; HOLD"}',
]


class FixedRoute:
    """Stands in for the trained classifier to force one strategy."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.queries: list[str] = []

    def predict(self, query: str) -> str:
        self.queries.append(query)
        return self.route


class FakeChat:
    """Scripted agent actions; IRCoT reasoning calls answered separately."""

    def __init__(self, script: list[str], reasoning: list[str] | None = None):
        self.script = list(script)
        self.reasoning = list(reasoning or ["I still need the GBP_USD bid price."])
        self.agent_calls: list[list[dict]] = []
        self.reasoning_calls: list[list[dict]] = []

    def __call__(self, messages, model=None, temperature=0, timeout=120):
        if "IRCoT" in messages[0]["content"]:
            self.reasoning_calls.append(messages)
            i = min(len(self.reasoning_calls) - 1, len(self.reasoning) - 1)
            text = self.reasoning[i] + " A second sentence that IRCoT discards."
            return {"content": text, "usage": {"total_tokens": 7}, "latency_ms": 1}
        self.agent_calls.append(messages)
        i = min(len(self.agent_calls) - 1, len(self.script) - 1)
        return {
            "content": self.script[i],
            "usage": {"total_tokens": 10},
            "latency_ms": 1,
        }


def run_agent(
    route,
    *,
    regime="balanced",
    script=SCRIPT,
    reasoning=None,
    big=False,
    max_steps=8,
    policy_kwargs=None,
):
    options = {"classifier": route if not isinstance(route, str) else FixedRoute(route)}
    options.update(policy_kwargs or {})
    agent = RealMemoryAgent(
        GOAL,
        live_tools(big=big),
        architecture="adaptive_rag",
        budget_regime=regime,
        max_steps=max_steps,
        policy_rule_assist=False,
        harness_steering=False,
        baseline_options=options,
    )
    chat = FakeChat(script, reasoning)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        result = agent.run("forex", orchestrator="langgraph")
    return agent, chat, result


class GeneratorContextTest(unittest.TestCase):
    """§3.1: the generator sees the query and the retrieved documents only."""

    def test_context_is_system_goal_latest_observation_and_current_turn(self):
        agent, chat, result = run_agent("B")
        self.assertIsInstance(agent.paper_policy, AdaptiveRAGPolicy)
        self.assertEqual(result.logs[-1].action, "finish")
        self.assertGreaterEqual(len(chat.agent_calls), 5)
        for n, ctx in enumerate(chat.agent_calls, 1):
            self.assertLessEqual(len(ctx), 4, ctx)
            self.assertEqual(ctx[0]["role"], "system")
            self.assertIn("Goal:", ctx[1]["content"])
            self.assertNotIn("assistant", [m["role"] for m in ctx])
            self.assertTrue(ctx[-1]["content"].startswith(f"Step {n}/"))
            if n > 1:
                # The latest observation turn is the previous tool result.
                self.assertTrue(ctx[2]["content"].startswith("Tool `"), ctx[2])
                self.assertEqual(len(ctx), 4)
            # Earlier step turns (and their memory blocks) never accumulate.
            self.assertEqual(sum(m["content"].startswith("Step ") for m in ctx), 1)
        # By step 5 the account summary (step 1) is no longer in the raw
        # context unless it was retrieved into the memory block.
        last = chat.agent_calls[4]
        self.assertNotIn("Tool `account_summary` result", json.dumps(last))


class RoutesTest(unittest.TestCase):
    def test_route_a_injects_no_memory(self):
        agent, chat, result = run_agent("A")
        for ctx in chat.agent_calls:
            self.assertNotIn("Retrieved memory", ctx[-1]["content"])
        self.assertTrue(all(not log.retrieved_ids for log in result.logs))
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["route_counts"]["A"], len(chat.agent_calls))
        self.assertEqual(meta["docs_retrieved"], 0)
        self.assertEqual(chat.reasoning_calls, [])

    def test_route_b_injects_at_most_k_docs_within_cap(self):
        for regime in ("strict", "balanced", "generous"):
            budget = get_budget(regime)
            agent, chat, _ = run_agent("B", regime=regime, big=True)
            traces = agent.paper_policy.traces
            retrieved = [t for t in traces if t.doc_ids]
            self.assertTrue(retrieved, regime)
            for t in traces:
                self.assertLessEqual(len(t.doc_ids), budget.max_retrievals_per_step)
                self.assertLessEqual(t.memory_tokens, budget.max_context_tokens)
                self.assertEqual(len(t.doc_ids), len(set(t.doc_ids)))
                self.assertLessEqual(t.iterations, 1)
            for ctx in chat.agent_calls:
                turn = ctx[-1]["content"]
                if "Retrieved memory:" in turn:
                    block = turn.split("Retrieved memory:\n", 1)[1].split("\n\n")[0]
                    self.assertLessEqual(count_tokens(block), budget.max_context_tokens)
            self.assertEqual(chat.reasoning_calls, [])

    def test_oversize_document_is_truncated_not_unretrievable(self):
        agent, _, _ = run_agent("B", regime="strict", big=True)
        policy = agent.paper_policy
        big_doc = next(
            d for d in policy.documents.values() if d.action == "account_summary"
        )
        self.assertGreater(count_tokens(big_doc.text), 75)
        hits = [t for t in policy.traces if big_doc.doc_id in t.doc_ids]
        self.assertTrue(hits, "a document larger than the cap was never retrieved")

    def test_route_c_reasoning_is_charged_and_stops_by_three_iterations(self):
        agent, chat, _ = run_agent("C")
        traces = [t for t in agent.paper_policy.traces if not t.empty_corpus]
        self.assertTrue(traces)
        for t in traces:
            self.assertLessEqual(t.iterations, 3)
            self.assertEqual(t.iterations, 3)  # sentences never say "answer is"
            self.assertEqual(t.reasoning_calls, 2)
            self.assertEqual(len(t.sentences), 2)
        self.assertEqual(
            len(chat.reasoning_calls), sum(t.reasoning_calls for t in traces)
        )
        charged = {
            k: v
            for k, v in agent.token_breakdown.items()
            if k.startswith(f"{REASONING_ROLE}:")
        }
        self.assertTrue(charged)
        self.assertEqual(sum(charged.values()), 7 * len(chat.reasoning_calls))
        agent_tokens = sum(
            v for k, v in agent.token_breakdown.items() if k.startswith("agent:")
        )
        self.assertEqual(agent.token_cost, agent_tokens + sum(charged.values()))
        # IRCoT keeps only the first generated sentence.
        self.assertNotIn("discards", " ".join(traces[0].sentences))

    def test_route_c_stops_when_sentence_states_the_answer(self):
        agent, chat, _ = run_agent(
            "C", reasoning=["So the answer is: balance 100901.98 USD."]
        )
        traces = [t for t in agent.paper_policy.traces if not t.empty_corpus]
        self.assertTrue(traces)
        for t in traces:
            self.assertEqual(t.iterations, 1)
            self.assertEqual(t.reasoning_calls, 1)

    def test_route_c_uses_reasoning_sentence_as_next_query(self):
        """IRCoT §3.1: the last CoT sentence is the next retrieval query."""
        policy = AdaptiveRAGPolicy(classifier=FixedRoute("C"))

        class Budget:
            max_retrievals_per_step = 1
            max_context_tokens = 210

        class Stub:
            goal = "Report the account balance."
            budget = Budget()

            def __init__(self):
                self.prompts = []

            def aux_llm(self, messages, *, role, model=None, temperature=None):
                self.prompts.append((role, messages[-1]["content"]))
                return "I still need the zanzibar rate."

        stub = Stub()
        policy.on_observation(stub, 1, "noop", {}, '{"status": "ok"}', "")
        policy.on_observation(stub, 2, "get_rate", {}, '{"zanzibar": "rate 9"}', "")
        policy.on_observation(stub, 3, "account_summary", {}, '{"balance": "5"}', "")
        text, ids = policy.step_context(stub, 4, [])
        # Iteration 1 (the query) retrieves the balance document; the
        # zanzibar document matches nothing in the query and is reached only
        # through the reasoning sentence.
        self.assertEqual(ids, ["arag-3", "arag-2"])
        self.assertIn("zanzibar", text)
        trace = policy.traces[-1]
        self.assertEqual((trace.iterations, trace.reasoning_calls), (3, 2))
        self.assertEqual({role for role, _ in stub.prompts}, {REASONING_ROLE})
        # The reasoning call sees the query and the documents collected so far.
        self.assertIn("Report the account balance.", stub.prompts[0][1])
        self.assertIn("[arag-3]", stub.prompts[0][1])


class BM25Test(unittest.TestCase):
    def test_rare_query_term_outranks_common_terms(self):
        index = BM25Index()
        index.add("common", "price update price update market price")
        index.add("rare", "price update for zanzibar")
        for i in range(6):
            index.add(f"filler{i}", f"price update market note {i}")
        ranked = index.rank("zanzibar price update")
        self.assertEqual(ranked[0], "rare")
        self.assertGreater(
            index.score("zanzibar price update", "rare"),
            index.score("zanzibar price update", "common"),
        )
        self.assertEqual(index.k1, 1.5)
        self.assertEqual(index.b, 0.75)

    def test_pack_respects_cap_and_truncates_oversize(self):
        texts = {"a": "word " * 500, "b": "short doc"}
        block, ids = pack_documents(["a", "b"], texts, 40)
        self.assertEqual(ids[0], "a")
        self.assertLessEqual(count_tokens(block), 40)

    def test_ircot_sentence_helpers(self):
        self.assertEqual(first_sentence("One thing. Two things."), "One thing.")
        self.assertTrue(sentence_terminates("So the answer is: 41.27."))
        self.assertFalse(sentence_terminates("I still need the RSI."))


class DedupTest(unittest.TestCase):
    def test_exact_repeat_is_stored_once_and_never_retrieved_twice(self):
        script = [
            SCRIPT[0],
            SCRIPT[1],
            SCRIPT[1],  # exact repeat: same action, args and observation
            SCRIPT[3],
            SCRIPT[4],
        ]
        agent, _, _ = run_agent("B", script=script, regime="generous")
        policy = agent.paper_policy
        self.assertEqual(policy.duplicates_skipped, 1)
        self.assertEqual(len(policy.documents), 3)
        self.assertEqual(len(policy.index), 3)
        texts = [d.text.split(" ", 2)[2] for d in policy.documents.values()]
        self.assertEqual(len(texts), len(set(texts)))
        for t in policy.traces:
            self.assertEqual(len(t.doc_ids), len(set(t.doc_ids)))

    def test_latest_observation_document_is_not_retrieved_again(self):
        agent, _, result = run_agent("B", regime="generous")
        policy = agent.paper_policy
        logs = [log for log in result.logs if log.action not in ("finish",)]
        for t in policy.traces:
            if t.step < 2:
                continue
            prev = logs[t.step - 2]
            prev_ids = [
                d.doc_id
                for d in policy.documents.values()
                if d.step == prev.step and d.action == prev.action
            ]
            for doc_id in prev_ids:
                self.assertNotIn(doc_id, t.doc_ids)


class ClassifierTest(unittest.TestCase):
    """§3.2: trained classifier and its automatic labels."""

    def test_default_classifier_loads_from_committed_json(self):
        self.assertTrue(DEFAULT_PATH.is_file())
        model = QueryComplexityClassifier.load_default()
        self.assertEqual(model.source, str(DEFAULT_PATH))
        self.assertIn(model.predict(GOAL + '\n{"rsi": 41.27}'), LABELS)
        proba = model.predict_proba(GOAL)
        self.assertAlmostEqual(sum(proba.values()), 1.0, places=6)
        info = model.info
        self.assertEqual(set(info["label_distribution"]), set(LABELS))
        self.assertIn("heldout_accuracy", info)
        self.assertIn("synthetic", info["configuration"])
        # The policy loads it by default.
        policy = AdaptiveRAGPolicy()
        self.assertEqual(policy.classifier.source, str(DEFAULT_PATH))

    def test_save_load_round_trip(self):
        import tempfile
        from pathlib import Path

        model = QueryComplexityClassifier.fit(
            [
                "recall the earlier balance",
                "observe the price now",
                "compile every earlier fact",
            ],
            ["B", "A", "C"],
            iterations=50,
            n_features=64,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            model.save(path)
            loaded = QueryComplexityClassifier.load(path)
        for q in ("recall the earlier balance", "observe the price now"):
            self.assertEqual(model.predict(q), loaded.predict(q))

    def test_labels_follow_paper_priority(self):
        docs = {
            "d1": "alpha code bravo",
            "d2": "bravo 42",
            "d3": "unrelated weather note",
        }
        # A wins whenever the current observation already has the facts, even
        # though B and C would also succeed.
        out = build_label(
            "find alpha code",
            "alpha code bravo",
            docs,
            ["alpha code bravo"],
            k=1,
            cap=130,
        )
        self.assertEqual((out.label, out.source), ("A", "A"))
        self.assertTrue(out.b_ok and out.c_ok)
        # B over C when one retrieval suffices.
        out = build_label(
            "find alpha code", "nothing here", docs, ["alpha code bravo"], k=1, cap=130
        )
        self.assertEqual((out.label, out.source), ("B", "B"))
        self.assertTrue(out.c_ok)
        # C when only the multi-step chain reaches the second (bridge) fact.
        out = build_label(
            "find the alpha code",
            "nothing here",
            docs,
            ["alpha code bravo", "bravo 42"],
            k=1,
            cap=130,
        )
        self.assertEqual((out.label, out.source), ("C", "C"))
        self.assertFalse(out.a_ok or out.b_ok)
        # Fallback (inductive bias) when no strategy succeeds.
        out = build_label("find alpha code", "nothing", docs, ["missing fact"], k=1)
        self.assertEqual((out.label, out.source), ("B", "fallback_B"))
        out = build_label(
            "find alpha code",
            "nothing",
            docs,
            ["missing fact", "another missing fact"],
            k=1,
        )
        self.assertEqual((out.label, out.source), ("C", "fallback_C"))

    def test_task_examples_use_only_earlier_observations(self):
        task = Task(
            id="toy__seed_3",
            task_type="t",
            horizon="short",
            stress="clean",
            description="Toy task.",
            steps=[
                TaskStep("record first", ["alpha fact"]),
                TaskStep("record second", ["beta fact"]),
                TaskStep("recall alpha", ["alpha fact"]),
            ],
            final_required=["alpha fact", "beta fact"],
            seed=3,
        )
        rows = examples_from_task(task)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r.label for r in rows[:2]], ["A", "A"])  # nothing needed
        self.assertEqual(rows[2].needed, ["alpha fact"])
        self.assertEqual(
            rows[2].label, "B"
        )  # beta (step 2) in context, alpha in memory
        self.assertEqual(rows[3].kind, "final")
        self.assertEqual(rows[0].base_task_id, "toy")


if __name__ == "__main__":
    unittest.main()
