"""Paper-faithful Agentic Plan Caching (`apc_paper`), driven through the live loop.

Each test runs ``RealMemoryAgent`` through the LangGraph orchestrator with a fake
LLM. The fake tools return the live MT5 raw-JSON payloads (the same shape as
``forex_tools``), so APC is exercised on what it really sees. Mechanisms under
test (Zhang et al., arXiv 2506.14852v2):

- the keyword cache key with exact matching (§3, B.4.3);
- the per-round Plan-Act loop: PlannerLM(q, responses) on a miss (Alg. 3), and
  LightLM(q, template, responses) with B.4.5 on a hit (Alg. 2), each re-invoked
  after every actor response;
- template creation from the (plan, response) log, only after a correct miss,
  through the B.4.4 filter (§3.1);
- LRU eviction (§4.4);
- persistence across tasks (Alg. 1).
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, ToolSpec
from baham.baselines.apc import (
    DEFAULT_CAPACITY,
    APCPolicy,
    normalize_keyword,
    parse_template,
)
from baham.models import Architecture

LARGE = "llama3.2:3b"
SMALL = "llama3.2:1b"

GOAL_EUR = (
    "Forex Portfolio Manager T1 Market Observation. Phase A: account_summary. "
    "Record balance and currency. Phase B: get_rsi for EUR_USD (period=14, H1). "
    "Done when final_answer restates balance, currency and the EUR_USD RSI, and "
    "states HOLD."
)
GOAL_GBP = (
    "Forex Portfolio Manager T9 Market Observation. Phase A: account_summary. "
    "Record balance and currency. Phase B: get_rsi for GBP_USD (period=14, H1). "
    "Done when final_answer restates balance, currency and the GBP_USD RSI, and "
    "states HOLD."
)
GOAL_EXPOSURE = (
    "Forex Portfolio Manager T6 Exposure Check. Phase A: account_summary. "
    "Phase B: get_rsi for EUR_USD (period=14, H1). Rule: EUR exposure limit is "
    "30 percent; a proposal raising it to 38 percent must be REJECT."
)
GOAL_STOP = (
    "Forex Portfolio Manager T8 Stop-Loss Management. Phase A: account_summary. "
    "Phase B: get_rsi for EUR_USD (period=14, H1). Rule: stop width is 25 pips."
)

# What the fake B.4.3 extractor answers per goal (raw, before normalisation).
KEYWORDS = {
    "T1 Market Observation": '  "Market Observation."  \n',
    "T9 Market Observation": "market observation",
    "T6 Exposure Check": "Exposure check",
    "T8 Stop-Loss Management": "stop-loss management",
}

# The B.4.4 filter's answer: generic, no entity names, no numbers.
FILTERED_TEMPLATE = {
    "task": "Observe the market for a currency pair and report the portfolio baseline.",
    "workflow": [
        ["message", "Call account_summary to read the account balance and currency."],
        ["output", "expected: account balance and account currency"],
        [
            "message",
            "Call get_rsi for the requested pair with the requested period and timeframe.",
        ],
        ["output", "expected: RSI value and signal for the pair"],
        ["answer", "Report balance, currency, the pair RSI and the decision."],
    ],
}

PLANNER_THOUGHT = "DECOMPOSITION-SECRET the task has two data phases"
ACTOR_THOUGHT = "ACTOR-VERBOSE-REASONING about the next tool"
RELAY_MARK = "Call finish now with this as final_answer:\n"


def _live_tools() -> dict[str, ToolSpec]:
    """Fake tools that return the live MT5 payload shapes (raw JSON, indent=2)."""

    def account_summary(_args: dict) -> str:
        return json.dumps(
            {
                "broker": "MetaTrader 5",
                "account": {
                    "id": "mt5-mock-account",
                    "alias": "MetaTrader 5 Mock Account",
                    "currency": "USD",
                    "balance": "10000.00",
                    "NAV": "10000.00",
                    "unrealizedPL": "0.00",
                    "openTradeCount": 0,
                    "openPositionCount": 0,
                },
            },
            indent=2,
        )

    def get_rsi(args: dict) -> str:
        return json.dumps(
            {
                "instrument": str(args.get("instrument", "EUR_USD")),
                "granularity": str(args.get("granularity", "H1")),
                "period": int(args.get("period", 14)),
                "rsi": 41.27,
                "signal": "neutral",
                "samples": 70,
            },
            indent=2,
        )

    return {
        "account_summary": ToolSpec(
            "account_summary", "Get account balance and NAV.", {}, account_summary
        ),
        "get_rsi": ToolSpec(
            "get_rsi",
            "Compute RSI for an instrument.",
            {"instrument": "str", "period": "int", "granularity": "str"},
            get_rsi,
        ),
    }


def _json_after(prompt: str, marker: str) -> list:
    """The one-line JSON list that follows ``marker`` in a prompt."""
    return json.loads(prompt.split(marker, 1)[1].split("\n", 1)[0])


def planner_responses(prompt: str) -> list[str]:
    return _json_after(prompt, "Actor responses so far (oldest first): ")


def adapter_responses(prompt: str) -> list[str]:
    return _json_after(prompt, "Past actor responses: ")


class FakeLLM:
    """Routes each call by its prompt: B.4.3, planner, B.4.4, B.4.5, or the actor."""

    def __init__(self, *, filter_output: str | None = None) -> None:
        self.calls: list[tuple[str, str, str]] = []  # (kind, model, prompt)
        self.filter_output = (
            json.dumps(FILTERED_TEMPLATE) if filter_output is None else filter_output
        )

    def __call__(self, messages, model=None, temperature=0, timeout=120):
        last = messages[-1]["content"]
        aux = not any(m["role"] == "system" for m in messages)
        if aux and "higher-level goal or intent of this query" in last:
            kind = "keyword"
            content = next(v for k, v in KEYWORDS.items() if k in last)
        elif aux and "You are the planner language model" in last:
            kind = "planner"
            content = self._planner(last)
        elif aux and "JSON trace:" in last:
            kind = "filter"
            content = self.filter_output
        elif aux and "Reference follow-up action plan" in last:
            kind = "adapter"
            current = last.split("Current task:")[1].split("\n")[0]
            pair = "GBP_USD" if "GBP_USD" in current else "EUR_USD"
            ref = last.split("Reference follow-up action plan (as a message): ")[1]
            ref = ref.split("\n")[0]
            content = json.dumps({"reasoning": "N/A", "message": f"[{pair}] {ref}"})
        else:
            kind = "actor"
            content = self._actor(last)
        self.calls.append((kind, model or "", last))
        return {"content": content, "usage": {"total_tokens": 10}, "latency_ms": 1}

    @staticmethod
    def _planner(prompt: str) -> str:
        """Plans from the responses so far, as App. D's planner turns do."""
        pair = "GBP_USD" if "GBP_USD" in prompt.split("Task:")[1] else "EUR_USD"
        n = len(planner_responses(prompt))
        if n == 0:
            return json.dumps(
                {
                    "reasoning": PLANNER_THOUGHT,
                    "decision": "request_additional_info",
                    "message": "Call account_summary to read the USD account balance.",
                }
            )
        if n == 1:
            return json.dumps(
                {
                    "reasoning": PLANNER_THOUGHT,
                    "decision": "request_additional_info",
                    "message": f"Call get_rsi for {pair} with period=14 and granularity H1.",
                }
            )
        return json.dumps(
            {
                "reasoning": PLANNER_THOUGHT,
                "decision": "provide_final_answer",
                "answer": f"Balance 10000.00 USD; {pair} RSI 41.27 (neutral). Decision: HOLD.",
            }
        )

    @staticmethod
    def _actor(turn: str) -> str:
        """Executes this step's planner message (the step's user turn)."""
        if RELAY_MARK in turn:
            answer = turn.split(RELAY_MARK, 1)[1].split("\n\nChoose")[0].strip()
            return json.dumps(
                {
                    "thought": ACTOR_THOUGHT,
                    "action": "finish",
                    "args": {},
                    "final_answer": answer,
                }
            )
        if "account_summary" in turn:
            return json.dumps(
                {"thought": ACTOR_THOUGHT, "action": "account_summary", "args": {}}
            )
        if "get_rsi" in turn:
            pair = "GBP_USD" if "GBP_USD" in turn else "EUR_USD"
            return json.dumps(
                {
                    "thought": ACTOR_THOUGHT,
                    "action": "get_rsi",
                    "args": {"instrument": pair, "period": 14, "granularity": "H1"},
                }
            )
        return json.dumps(
            {"thought": ACTOR_THOUGHT, "action": "finish", "final_answer": "?"}
        )

    def prompts(self, kind: str) -> list[str]:
        return [p for k, _, p in self.calls if k == kind]

    def models(self, kind: str) -> list[str]:
        return [m for k, m, _ in self.calls if k == kind]


def run_episode(
    goal: str,
    cache_path: Path,
    *,
    success: bool = True,
    capacity: int = DEFAULT_CAPACITY,
    fake: FakeLLM | None = None,
    horizon_floor: int = 0,
):
    """One task of the stream: run the live loop, then score (as forex.py does)."""
    fake = fake or FakeLLM()
    agent = RealMemoryAgent(
        goal,
        _live_tools(),
        architecture=Architecture.APC_PAPER,
        model=LARGE,
        max_steps=8,
        temperature=0.0,
        harness_steering=False,
        policy_rule_assist=False,
        horizon_floor=horizon_floor,
        baseline_options={"cache_path": cache_path, "capacity": capacity},
    )
    with patch("baham.agents.base.call_chat", side_effect=fake):
        result = agent.run("forex", orchestrator="langgraph")
        agent.paper_policy.on_scored(agent, success and result.success)
    return agent, fake, result


def cache_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class APCPaperTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.cache_path = self.dir / "apc_cache" / "seed1_balanced.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # Alg. 3: the large planner is re-invoked after every actor response.
    def test_miss_runs_planner_once_per_actor_step_with_all_prior_responses(self) -> None:
        agent, fake, result = run_episode(GOAL_EUR, self.cache_path)
        self.assertEqual(result.steps, 3)
        self.assertEqual([log.action for log in result.logs],
                         ["account_summary", "get_rsi", "finish"])
        planner_prompts = fake.prompts("planner")
        self.assertEqual(len(planner_prompts), result.steps)
        self.assertEqual(fake.models("planner"), [LARGE] * 3)
        self.assertEqual(fake.prompts("adapter"), [])
        # Round k receives the responses of rounds 1..k-1: action + raw observation.
        seen = [planner_responses(p) for p in planner_prompts]
        self.assertEqual([len(r) for r in seen], [0, 1, 2])
        self.assertTrue(seen[1][0].startswith("account_summary {} -> "))
        self.assertIn('"balance": "10000.00"', seen[1][0])
        self.assertEqual(seen[2][0], seen[1][0])
        self.assertIn('get_rsi {"granularity": "H1"', seen[2][1])
        self.assertIn('"rsi": 41.27', seen[2][1])
        # The actor's reasoning is not part of its response.
        self.assertTrue(all(ACTOR_THOUGHT not in r for r in seen[2]))

        # Each step's user turn carries that step's planner message.
        turns = fake.prompts("actor")
        self.assertIn("APC planner message (round 1, large planner)", turns[0])
        self.assertIn("Call account_summary", turns[0])
        self.assertIn("round 2", turns[1])
        self.assertIn("Call get_rsi for EUR_USD", turns[1])
        self.assertNotIn("Call get_rsi", turns[0])
        # The planner's o is relayed; the actor finishes with it.
        self.assertIn(RELAY_MARK, turns[2])
        # (The shared harness's final-answer salvage may append evidence.)
        self.assertTrue(
            result.final_answer.startswith(
                "Balance 10000.00 USD; EUR_USD RSI 41.27 (neutral). Decision: HOLD."
            )
        )
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["planner_rounds"], 3)
        self.assertEqual(meta["final_output_rounds"], 1)
        bd = agent.token_breakdown
        self.assertEqual(bd[f"apc_planner:{LARGE}"], 30)  # 3 charged calls
        self.assertEqual(agent.token_cost, sum(bd.values()))

    # (a) + (f): miss -> write; same keyword on the next task -> LightLM per round.
    def test_miss_writes_then_same_keyword_hits_with_small_model_per_round(self) -> None:
        first, _, _ = run_episode(GOAL_EUR, self.cache_path)
        meta1 = first.paper_policy.metadata()
        self.assertEqual(meta1["keyword"], "market observation")
        self.assertFalse(meta1["hit"])
        self.assertEqual(meta1["write_status"], "written")
        self.assertEqual(meta1["cache_size"], 1)
        bd1 = first.token_breakdown
        for key in (f"apc_keyword:{SMALL}", f"apc_planner:{LARGE}",
                    f"apc_filter:{SMALL}", f"agent:{LARGE}"):
            self.assertIn(key, bd1)
        self.assertNotIn(f"apc_adapter:{SMALL}", bd1)
        stored = cache_file(self.cache_path)["entries"]
        self.assertEqual([e["keyword"] for e in stored], ["market observation"])

        # A NEW agent and policy (the next task), sharing only the cache file.
        second, fake2, result2 = run_episode(GOAL_GBP, self.cache_path)
        meta2 = second.paper_policy.metadata()
        self.assertTrue(meta2["hit"])
        self.assertEqual(meta2["template_id"], meta1["written_template_id"])
        self.assertEqual(meta2["plan_source"], "small_adapter")
        bd2 = second.token_breakdown
        self.assertIn(f"apc_adapter:{SMALL}", bd2)
        self.assertFalse(any(k.startswith("apc_planner") for k in bd2), bd2)
        self.assertFalse(any(k.startswith("apc_filter") for k in bd2), bd2)
        self.assertEqual(fake2.prompts("planner"), [])
        # LightLM once per actor step, on the small model.
        adapter_prompts = fake2.prompts("adapter")
        self.assertEqual(len(adapter_prompts), result2.steps)
        self.assertEqual(fake2.models("adapter"), [SMALL] * result2.steps)
        self.assertEqual(
            [log.action for log in result2.logs], ["account_summary", "get_rsi", "finish"]
        )
        # Each B.4.5 call: the next template item, the cached task, the current
        # task, the plans issued so far and ALL actor responses so far.
        refs = [
            p.split("Reference follow-up action plan (as a message): ")[1].split("\n")[0]
            for p in adapter_prompts
        ]
        self.assertEqual(
            refs,
            [FILTERED_TEMPLATE["workflow"][0][1], FILTERED_TEMPLATE["workflow"][2][1],
             FILTERED_TEMPLATE["workflow"][4][1]],
        )
        self.assertIn("Reference task: " + FILTERED_TEMPLATE["task"], adapter_prompts[0])
        self.assertIn("Current task: " + GOAL_GBP, adapter_prompts[0])
        self.assertEqual([len(adapter_responses(p)) for p in adapter_prompts], [0, 1, 2])
        self.assertIn('"rsi": 41.27', adapter_responses(adapter_prompts[2])[1])
        self.assertIn("[GBP_USD] Call account_summary", adapter_prompts[1])
        # The adapted answer item is LightLM's o, relayed to the actor.
        self.assertTrue(
            result2.final_answer.startswith("[GBP_USD] " + FILTERED_TEMPLATE["workflow"][4][1])
        )
        turns = fake2.prompts("actor")
        self.assertIn("round 2, small planner, cached template", turns[1])
        self.assertIn("[GBP_USD] Call get_rsi", turns[1])
        # The hit never rewrites the template.
        self.assertEqual(meta2["write_status"], "not_written:hit")
        self.assertIsNone(meta2["written_template_id"])
        self.assertEqual(
            cache_file(self.cache_path)["entries"][0]["template"], stored[0]["template"]
        )

    # A refused finish (horizon floor) is the actor's response; the loop continues.
    def test_refused_finish_is_a_response_and_the_loop_continues(self) -> None:
        agent, fake, result = run_episode(GOAL_EUR, self.cache_path, horizon_floor=4)
        self.assertEqual(result.steps, 4)
        self.assertEqual(
            [log.action for log in result.logs],
            ["account_summary", "get_rsi", "blocked_finish", "finish"],
        )
        planner_prompts = fake.prompts("planner")
        self.assertEqual(len(planner_prompts), 4)
        last = planner_responses(planner_prompts[3])
        self.assertEqual(len(last), 3)
        self.assertTrue(last[2].startswith("finish refused -> Sustained monitoring phase"))
        trace = json.loads(agent.paper_policy.filter_prompt.split("JSON trace: ", 1)[1])
        kinds = [item[0] for item in trace["workflow"]]
        self.assertEqual(
            kinds, ["message", "output", "message", "output", "message", "output", "answer"]
        )
        self.assertIn(RELAY_MARK.strip(), trace["workflow"][4][1])
        self.assertIn("finish refused", trace["workflow"][5][1])

    # (b): a failed miss writes nothing (the file exists but holds no entry).
    def test_failed_episode_writes_nothing(self) -> None:
        agent, fake, _ = run_episode(GOAL_EUR, self.cache_path, success=False)
        meta = agent.paper_policy.metadata()
        self.assertFalse(meta["hit"])
        self.assertEqual(meta["write_status"], "not_written:failed_run")
        self.assertEqual(fake.prompts("filter"), [])
        self.assertTrue(self.cache_path.exists())  # created if absent
        self.assertEqual(cache_file(self.cache_path)["entries"], [])
        # So the next same-keyword task misses again.
        nxt, _, _ = run_episode(GOAL_GBP, self.cache_path)
        self.assertFalse(nxt.paper_policy.metadata()["hit"])

    # (c): matching is exact on the normalised keyword.
    def test_keyword_match_is_exact(self) -> None:
        run_episode(GOAL_EUR, self.cache_path)
        other, fake, _ = run_episode(GOAL_EXPOSURE, self.cache_path)
        meta = other.paper_policy.metadata()
        self.assertEqual(meta["keyword"], "exposure check")
        self.assertFalse(meta["hit"])
        self.assertTrue(fake.prompts("planner"))
        self.assertEqual(fake.prompts("adapter"), [])

        # A near-identical keyword is still a miss: no fuzzy fallback (§3.2).
        policy = APCPolicy(cache_path=self.cache_path)
        policy.cache.load()
        self.assertIsNotNone(policy.cache.lookup("market observation"))
        self.assertIsNone(policy.cache.lookup("market observations"))
        self.assertIsNone(policy.cache.lookup("market"))
        # Normalisation is presentation only (case, whitespace, quotes, full stop).
        self.assertEqual(normalize_keyword('  "Market  Observation."\n'), "market observation")

    # (d): the template log is the (plan, response) sequence + o, then filtered.
    def test_template_log_is_plan_response_sequence_and_stored_template_is_filtered(
        self,
    ) -> None:
        agent, fake, _ = run_episode(GOAL_EUR, self.cache_path)
        filter_prompts = fake.prompts("filter")
        self.assertEqual(len(filter_prompts), 1)
        self.assertEqual(fake.models("filter"), [SMALL])
        prompt = filter_prompts[0]
        trace = json.loads(prompt.split("JSON trace: ", 1)[1])
        self.assertEqual(trace["task"], GOAL_EUR)
        wf = trace["workflow"]
        self.assertEqual([i[0] for i in wf], ["message", "output", "message", "output", "answer"])
        # (plan_1, response_1), (plan_2, response_2), then o (Alg. 3 l. 8, l. 11).
        self.assertEqual(wf[0][1], "Call account_summary to read the USD account balance.")
        self.assertTrue(wf[1][1].startswith("account_summary {} -> "))
        self.assertIn('"balance": "10000.00"', wf[1][1])
        self.assertEqual(wf[2][1], "Call get_rsi for EUR_USD with period=14 and granularity H1.")
        self.assertTrue(wf[3][1].startswith("get_rsi "))
        # o is the planner's final output, not the harness-salvaged finish text.
        self.assertEqual(
            wf[4][1], "Balance 10000.00 USD; EUR_USD RSI 41.27 (neutral). Decision: HOLD."
        )
        # Step (1), the rule-based filter: no verbose reasoning in the log.
        self.assertNotIn(PLANNER_THOUGHT, prompt)
        self.assertNotIn(ACTOR_THOUGHT, prompt)

        stored = cache_file(self.cache_path)["entries"][0]["template"]
        blob = json.dumps(stored)
        self.assertIsNone(re.search(r"\d", blob), blob)
        for entity in ("EUR_USD", "USD", "mt5-mock-account", "MetaTrader"):
            self.assertNotIn(entity, blob)
        self.assertEqual(stored, parse_template(json.dumps(FILTERED_TEMPLATE)))

    def test_invalid_filter_output_writes_nothing(self) -> None:
        bad = FakeLLM(filter_output='{"workflow": [["output", "x"], ["answer", "y"]]}')
        agent, _, _ = run_episode(GOAL_EUR, self.cache_path, fake=bad)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["write_status"], "not_written:filter_output_invalid")
        self.assertEqual(cache_file(self.cache_path)["entries"], [])

    # (e): LRU evicts the least recently USED entry; a hit refreshes recency.
    def test_lru_evicts_least_recently_used_and_hit_refreshes(self) -> None:
        run_episode(GOAL_EUR, self.cache_path, capacity=2)  # write A
        run_episode(GOAL_EXPOSURE, self.cache_path, capacity=2)  # write B
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["market observation", "exposure check"],
        )
        hit, _, _ = run_episode(GOAL_GBP, self.cache_path, capacity=2)  # hit A
        self.assertTrue(hit.paper_policy.metadata()["hit"])
        # The hit's recency refresh is persisted (A is now most recent).
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["exposure check", "market observation"],
        )
        third, _, _ = run_episode(GOAL_STOP, self.cache_path, capacity=2)  # write C
        meta = third.paper_policy.metadata()
        self.assertEqual(meta["evicted"], ["exposure check"])
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["market observation", "stop-loss management"],
        )
        self.assertEqual(meta["cache_size"], 2)

    # (f): persistence between policy instances; atomic writes leave no temp files.
    def test_cache_persists_between_policy_instances(self) -> None:
        self.assertFalse(self.cache_path.exists())
        agent, _, _ = run_episode(GOAL_EUR, self.cache_path)
        written = agent.paper_policy.metadata()["written_template_id"]
        fresh = APCPolicy(cache_path=self.cache_path)
        fresh.cache.load()
        self.assertEqual(fresh.cache.keywords(), ["market observation"])
        self.assertEqual(fresh.cache.lookup("market observation")["template_id"], written)
        leftovers = [p.name for p in self.cache_path.parent.iterdir()]
        self.assertEqual(leftovers, [self.cache_path.name])
        self.assertEqual(cache_file(self.cache_path)["eviction"], "lru")

    def test_default_capacity_is_the_papers_main_configuration(self) -> None:
        self.assertEqual(DEFAULT_CAPACITY, 100)
        self.assertEqual(APCPolicy().cache.capacity, 100)
        self.assertEqual(APCPolicy().small_model, SMALL)


if __name__ == "__main__":
    unittest.main()
