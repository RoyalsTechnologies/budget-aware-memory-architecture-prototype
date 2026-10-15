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
from baham.agents.forex import forex_tools
from baham.baselines.adaptive_rag import (
    REASONING_ROLE,
    AdaptiveRAGPolicy,
    BM25Index,
    first_sentence,
    pack_documents,
    sentence_terminates,
    split_passages,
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
from baham.integrations.metatrader5 import MT5Client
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
        strict_comparison=True,
        baseline_options=options,
    )
    chat = FakeChat(script, reasoning)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        result = agent.run("forex", orchestrator="langgraph")
    return agent, chat, result


class GeneratorContextTest(unittest.TestCase):
    """§3.1: the generator sees the query and the retrieved passages only."""

    def test_context_is_system_goal_latest_observation_and_current_turn(self):
        agent, chat, result = run_agent("B")
        self.assertIsInstance(agent.paper_policy, AdaptiveRAGPolicy)
        self.assertTrue(agent.strict_comparison)
        self.assertEqual(result.logs[-1].action, "finish")
        self.assertGreaterEqual(len(chat.agent_calls), 5)
        for n, ctx in enumerate(chat.agent_calls, 1):
            self.assertLessEqual(len(ctx), 4, ctx)
            self.assertEqual(ctx[0]["role"], "system")
            self.assertIn("Goal:", ctx[1]["content"])
            self.assertNotIn("assistant", [m["role"] for m in ctx])
            self.assertTrue(ctx[-1]["content"].startswith(f"Step {n}/"))
            if n > 1:
                self.assertTrue(ctx[2]["content"].startswith("Tool `"), ctx[2])
                self.assertEqual(len(ctx), 4)
            self.assertEqual(sum(m["content"].startswith("Step ") for m in ctx), 1)
        last = chat.agent_calls[4]
        self.assertNotIn("Tool `account_summary` result", json.dumps(last))

    def test_query_has_goal_last_thought_and_latest_observation(self):
        route = FixedRoute("A")
        run_agent(route)
        # The classifier query: "Step t/T" as the step prompt shows it, then
        # goal + last thought + latest observation.
        self.assertEqual(route.queries[0], f"Step 1/8\n{GOAL}")
        second = route.queries[1]
        self.assertTrue(second.startswith(f"Step 2/8\n{GOAL}"))
        self.assertIn("Intent: account", second)  # thought of the step-1 action
        self.assertIn('"balance": "100901.98"', second)  # step-1 observation
        self.assertIn("Intent: eur", route.queries[2])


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

    def test_route_b_injects_at_most_k_passages_within_cap(self):
        for regime in ("strict", "balanced", "generous"):
            budget = get_budget(regime)
            agent, chat, _ = run_agent("B", regime=regime, big=True)
            traces = agent.paper_policy.traces
            self.assertTrue([t for t in traces if t.doc_ids], regime)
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

    def test_route_c_reasoning_is_charged_and_stops_by_three_iterations(self):
        agent, chat, _ = run_agent("C")
        traces = [t for t in agent.paper_policy.traces if not t.empty_corpus]
        self.assertTrue(traces)
        for t in traces:
            self.assertEqual(t.iterations, 3)  # sentences never say "answer is:"
            self.assertEqual(t.reasoning_calls, 2)
            self.assertEqual(len(t.sentences), 2)
            self.assertEqual(len(t.iteration_hits), 3)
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
        self.assertNotIn("discards", " ".join(traces[0].sentences))

    def test_route_c_stops_on_ircot_answer_string_only(self):
        agent, _, _ = run_agent(
            "C", reasoning=["So the answer is: balance 100901.98 USD."]
        )
        traces = [t for t in agent.paper_policy.traces if not t.empty_corpus]
        self.assertTrue(traces)
        for t in traces:
            self.assertEqual((t.iterations, t.reasoning_calls), (1, 1))
        # Without the colon it is not IRCoT's stop string.
        agent, _, _ = run_agent("C", reasoning=["The answer is unclear so far."])
        traces = [t for t in agent.paper_policy.traces if not t.empty_corpus]
        self.assertTrue(all(t.iterations == 3 for t in traces))


class _Budget:
    def __init__(self, k: int, cap: int) -> None:
        self.max_retrievals_per_step = k
        self.max_context_tokens = cap


class _Stub:
    """Minimal agent: goal, budget and a scripted, recorded reasoning call."""

    def __init__(self, goal: str, k: int, cap: int, sentence: str) -> None:
        self.goal = goal
        self.budget = _Budget(k, cap)
        self.max_steps = 10
        self.sentence = sentence
        self.prompts: list[tuple[str, str]] = []

    def aux_llm(self, messages, *, role, model=None, temperature=None):
        self.prompts.append((role, messages[-1]["content"]))
        return self.sentence


def _price(inst: str, bid: str) -> str:
    return json.dumps(
        {
            "broker": "mt5",
            "prices": [
                {
                    "type": "PRICE",
                    "instrument": inst,
                    "symbol": inst.replace("_", ""),
                    "bids": [{"price": bid}],
                    "asks": [{"price": bid}],
                }
            ],
        },
        indent=2,
    )


class MultiStepContextTest(unittest.TestCase):
    """ARAG audit finding 1: the newest sentence's passages must reach context."""

    def _policy(self, route: str, stub: _Stub) -> AdaptiveRAGPolicy:
        policy = AdaptiveRAGPolicy(classifier=FixedRoute(route))
        account = json.dumps(
            {
                "broker": "mt5",
                "account": {"currency": "CHF", "balance": "48213.55"},
            },
            indent=2,
        )
        policy.on_observation(stub, 1, "account_summary", {}, account, "")
        for i, (inst, bid) in enumerate(
            [("EUR_CHF", "0.93112"), ("GBP_CAD", "1.71204"), ("EUR_CHF", "0.93140")],
            2,
        ):
            policy.on_observation(
                stub, i, "get_prices", {"instruments": inst}, _price(inst, bid), ""
            )
        return policy

    def test_route_c_changes_generator_context_versus_route_b(self):
        goal = "Watch EUR_CHF prices and report."
        b_stub = _Stub(goal, 1, 130, "")
        b_text, b_ids = self._policy("B", b_stub).step_context(b_stub, 5, [])
        c_stub = _Stub(goal, 1, 130, "I still need the account balance and currency.")
        c_policy = self._policy("C", c_stub)
        c_text, c_ids = c_policy.step_context(c_stub, 5, [])
        account_passages = c_policy.records["arag-1"].passage_ids
        # B: one retrieval for the query; the account passage never appears.
        self.assertFalse(set(account_passages) & set(b_ids))
        self.assertNotIn('"balance": "48213.55"', b_text)
        # C: iteration 1 = the same price passage; iteration 2 (the reasoning
        # sentence) retrieves the account passage, which is packed first.
        trace = c_policy.traces[-1]
        self.assertFalse(set(account_passages) & set(trace.iteration_hits[0]))
        self.assertTrue(set(account_passages) & set(trace.iteration_hits[1]))
        self.assertIn(c_ids[0], account_passages)
        self.assertIn('"balance": "48213.55"', c_text)
        # The reasoner at iteration 2 already sees the passage it retrieved.
        self.assertEqual(len(c_stub.prompts), 2)
        self.assertNotIn("48213.55", c_stub.prompts[0][1])
        self.assertIn("48213.55", c_stub.prompts[1][1])
        self.assertEqual({role for role, _ in c_stub.prompts}, {REASONING_ROLE})


class PassageTest(unittest.TestCase):
    """RAG §4: short passages, so k operates and no fact is cut."""

    @classmethod
    def setUpClass(cls) -> None:
        tools = forex_tools(MT5Client(mock=True), allow_orders=False, max_units=10)
        cls.prices = tools["get_prices"].fn(
            {"instruments": "EUR_USD,GBP_USD,USD_JPY,AUD_USD"}
        )
        cls.candles = tools["get_candles"].fn(
            {"instrument": "EUR_USD", "count": 12, "granularity": "H1"}
        )
        # A long candle request is cut by the tool (6,000 chars) and the loop
        # (4,000 chars), so it reaches memory as invalid JSON.
        cls.long_candles = tools["get_candles"].fn(
            {"instrument": "EUR_USD", "count": 40, "granularity": "H1"}
        )[:4000]

    def _check(self, action, args, payload, facts, *, chunked: bool):
        out = {}
        for regime in ("strict", "balanced", "generous"):
            budget = get_budget(regime)
            k, cap = budget.max_retrievals_per_step, budget.max_context_tokens
            passages = split_passages(3, action, args, payload, cap, k)
            out[regime] = passages
            self.assertGreater(len(passages), 1, (regime, action))
            share = 0
            for text in passages:
                self.assertTrue(text.startswith(f"step 3 {action} "))
                size = count_tokens(f"[arag-12.34] {text}")
                # Never truncated when packed alone ...
                self.assertLessEqual(size, cap, (regime, text))
                share += size <= cap // k + 12
            if chunked:
                # ... and windows take about a 1/k share of the cap (a single
                # JSON leaf such as a timestamp is kept whole).
                self.assertGreaterEqual(share / len(passages), 0.8, regime)
            joined = "\n".join(passages)
            for fact in facts:
                self.assertIn(fact, joined, (regime, action))
        return out

    def test_price_items_become_passages_with_every_fact(self):
        data = json.loads(self.prices)
        facts = [f'"price": "{p["bids"][0]["price"]}"' for p in data["prices"]]
        facts += [f'"instrument": "{p["instrument"]}"' for p in data["prices"]]
        out = self._check(
            "get_prices", {"instruments": "4 pairs"}, self.prices, facts, chunked=False
        )
        # One passage per instrument price when the item fits the cap, and
        # each passage names its instrument next to its bid.
        for regime in ("balanced", "generous"):
            self.assertEqual(len(out[regime]), len(data["prices"]))
            for price, text in zip(data["prices"], out[regime]):
                self.assertIn(f'"instrument": "{price["instrument"]}"', text)
                self.assertIn(f'"price": "{price["bids"][0]["price"]}"', text)

    def test_candle_windows_become_passages_with_every_close(self):
        data = json.loads(self.candles)
        facts = [f'"c": "{c["mid"]["c"]}"' for c in data["candles"]]
        self._check(
            "get_candles", {"instrument": "EUR_USD"}, self.candles, facts, chunked=True
        )

    def test_harness_truncated_json_is_chunked_by_line_without_cutting(self):
        with self.assertRaises(json.JSONDecodeError):
            json.loads(self.long_candles)
        lines = [ln.strip() for ln in self.long_candles.splitlines()]
        facts = [ln.rstrip(",") for ln in lines[:-1] if ln.startswith('"c": ')]
        self.assertGreater(len(facts), 10)
        self._check(
            "get_candles",
            {"instrument": "EUR_USD"},
            self.long_candles,
            facts,
            chunked=True,
        )

    def test_more_than_one_passage_packs_and_k_operates(self):
        stub = _Stub("Report the EUR_USD price and candles time.", 5, 210, "")
        policy = AdaptiveRAGPolicy(classifier=FixedRoute("B"))
        policy.on_observation(
            stub, 1, "get_prices", {"instruments": "4 pairs"}, self.prices, ""
        )
        policy.on_observation(
            stub, 2, "get_candles", {"instrument": "EUR_USD"}, self.candles, ""
        )
        policy.on_observation(stub, 3, "noop", {}, '{"status": "ok"}', "")
        self.assertGreater(len(policy.passages), 5)
        text, ids = policy.step_context(stub, 4, [])
        self.assertGreater(len(ids), 1)  # several passages pack together
        self.assertLessEqual(len(ids), 5)
        self.assertLessEqual(count_tokens(text), 210)
        stub.budget = _Budget(2, 210)
        _, ids2 = policy.step_context(stub, 5, [])
        self.assertEqual(len(ids2), 2)

    def test_oversize_record_is_split_not_cut(self):
        agent, _, _ = run_agent("B", regime="strict", big=True)
        policy = agent.paper_policy
        record = next(
            r for r in policy.records.values() if r.action == "account_summary"
        )
        self.assertGreater(len(record.passage_ids), 1)
        joined = "\n".join(policy.passages[p] for p in record.passage_ids)
        lines = [ln.strip().rstrip(",") for ln in record.observation.splitlines()]
        facts = [ln for ln in lines[:-1] if ln.startswith('"pl": ')]
        self.assertGreater(len(facts), 20)
        for fact in facts + ['"balance": "100901.98"', '"currency": "USD"']:
            self.assertIn(fact, joined)
        for pid in record.passage_ids:
            self.assertLessEqual(count_tokens(f"[{pid}] {policy.passages[pid]}"), 75)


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

    def test_lucene_defaults_and_repeated_query_terms_sum(self):
        index = BM25Index()
        self.assertEqual((index.k1, index.b), (1.2, 0.75))
        index.add("a", "zanzibar rate")
        index.add("b", "other text")
        one = index.score("zanzibar", "a")
        self.assertGreater(one, 0)
        self.assertAlmostEqual(index.score("zanzibar zanzibar", "a"), 2 * one)
        self.assertEqual(AdaptiveRAGPolicy(classifier=FixedRoute("A")).index.k1, 1.2)

    def test_pack_respects_cap_and_truncates_oversize(self):
        texts = {"a": "word " * 500, "b": "short doc"}
        block, ids = pack_documents(["a", "b"], texts, 40)
        self.assertEqual(ids[0], "a")
        self.assertLessEqual(count_tokens(block), 40)

    def test_ircot_sentence_helpers(self):
        self.assertEqual(first_sentence("One thing. Two things."), "One thing.")
        self.assertTrue(sentence_terminates("So the answer is: 41.27."))
        self.assertFalse(sentence_terminates("The answer is unclear."))
        self.assertFalse(sentence_terminates("I still need the RSI."))


class DedupTest(unittest.TestCase):
    def test_exact_repeat_is_stored_once_and_never_retrieved_twice(self):
        script = [SCRIPT[0], SCRIPT[1], SCRIPT[1], SCRIPT[3], SCRIPT[4]]
        agent, _, _ = run_agent("B", script=script, regime="generous")
        policy = agent.paper_policy
        self.assertEqual(policy.duplicates_skipped, 1)
        self.assertEqual(len(policy.records), 3)
        self.assertEqual(len(policy.index), len(policy.passages))
        for t in policy.traces:
            self.assertEqual(len(t.doc_ids), len(set(t.doc_ids)))

    def test_latest_record_passages_are_not_retrieved_again(self):
        agent, _, result = run_agent("B", regime="generous")
        policy = agent.paper_policy
        by_step = {r.step: r for r in policy.records.values()}
        for t in policy.traces:
            prev = by_step.get(t.step - 1)
            if prev is None:
                continue
            self.assertFalse(set(prev.passage_ids) & set(t.doc_ids), t)


class ClassifierTest(unittest.TestCase):
    """§3.2: trained classifier and its automatic labels."""

    def test_default_classifier_loads_from_committed_json(self):
        self.assertTrue(DEFAULT_PATH.is_file())
        model = QueryComplexityClassifier.load_default()
        self.assertEqual(model.source, str(DEFAULT_PATH))
        self.assertIn(model.predict(GOAL + '\n{"rsi": 41.27}'), LABELS)
        self.assertIn("thought", model.info["query"])
        proba = model.predict_proba(GOAL)
        self.assertAlmostEqual(sum(proba.values()), 1.0, places=6)
        info = model.info
        self.assertEqual(set(info["label_distribution"]), set(LABELS))
        self.assertIn("heldout_accuracy", info)
        self.assertIn("synthetic", info["configuration"])
        # The policy loads it by default.
        policy = AdaptiveRAGPolicy()
        self.assertEqual(policy.classifier.source, str(DEFAULT_PATH))

    def test_step_position_stays_informative(self):
        from baham.baselines.adaptive_rag_classifier import (
            _features,
            position_features,
        )

        late = "Step 39/45\nGoal."
        early = "Step 5/45\nGoal."
        self.assertNotEqual(position_features(late), position_features(early))
        self.assertNotEqual(_features(late, 4096), _features(early, 4096))
        refusal = (
            "Finish refused: the final report is accepted from step 40 of 45. "
            "This is step 39."
        )
        now = position_features(f"Step 40/45\nGoal.\n{refusal}")
        before = position_features(f"Step 30/45\nGoal.\n{refusal}")
        self.assertIn("pos:floor_gap=<=0", now)
        self.assertIn("pos:floor_gap=4-10", before)
        self.assertEqual(position_features("Goal without a step line."), [])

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
