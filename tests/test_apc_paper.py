"""Paper-faithful Agentic Plan Caching (`apc_paper`), driven through the live loop.

Each test runs ``RealMemoryAgent`` in strict comparison mode through the
LangGraph orchestrator with a fake LLM. The fake tools return the live MT5
raw-JSON payloads (the same shape as ``forex_tools``).

Mechanisms under test (Zhang et al., arXiv 2506.14852v2):

- the keyword cache key, with exact matching (§3, B.4.3);
- the Plan-Act loop ``while o is None``:
  - PlannerLM (Minion supervisor chat) on a miss (Alg. 3);
  - LightLM (B.4.5) on a hit (Alg. 2);
  - only the planner's o ends the loop, and no LM call is made after o, even
    under a horizon floor;
- template creation from the (plan, response) log, only after a correct miss,
  through the B.4.4 filter plus echo/digit/entity rejection (§3.1);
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
    DEFAULT_MAX_ROUNDS,
    APCPolicy,
    normalize_keyword,
    parse_template,
)
from baham.models import Architecture

LARGE = "llama3.2:3b"
SMALL = "llama3.2:1b"
MAX_STEPS = 8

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

# What the fake B.4.3 extractor answers per goal (raw, before normalisation),
# including the label echo a 1B model produces live.
KEYWORDS = {
    "T1 Market Observation": 'task/keyword: "Market Observation."',
    "T9 Market Observation": "market observation",
    "T6 Exposure Check": "Keyword: Exposure check",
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
COT_THOUGHT = "COT-SECRET what information we have gathered"
ACTOR_THOUGHT = "ACTOR-VERBOSE-REASONING about the next tool"
RELAY_MARK = "Call finish now with exactly this as final_answer:\n"
INITIAL_MARK = "We need to perform the following task."
COT_MARK = "Here is the response from the language model:"
SYNTH_MARK = "Here is the detailed response from the step-by-step reasoning phase."
FINAL_MARK = "This is your final round."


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


def adapter_responses(prompt: str) -> list[str]:
    marker = "Past actor responses: "
    return json.loads(prompt.split(marker, 1)[1].split("\n", 1)[0])


class FakeLLM:
    """Routes each call: B.4.3, Minion supervisor, B.4.4, B.4.5, or the actor.

    ``planner_mode``: "normal" (the final answer after two responses) or
    "never_final" (always requests more and never emits o).
    ``actor_mode``: "relay" (finish with exactly o) or "paraphrase".
    ``filter_output``: a JSON string, or "ECHO" to return the trace unchanged.
    """

    def __init__(
        self,
        *,
        filter_output: str | None = None,
        planner_mode: str = "normal",
        actor_mode: str = "relay",
    ) -> None:
        self.calls: list[tuple[str, str, str, str]] = []  # kind, model, last, full
        self.filter_output = (
            json.dumps(FILTERED_TEMPLATE) if filter_output is None else filter_output
        )
        self.planner_mode = planner_mode
        self.actor_mode = actor_mode

    def __call__(self, messages, model=None, temperature=0, timeout=120):
        last = messages[-1]["content"]
        full = "\n".join(m["content"] for m in messages)
        aux = not any(m["role"] == "system" for m in messages)
        if aux and "higher-level goal or intent of this query" in last:
            kind = "keyword"
            content = next(v for k, v in KEYWORDS.items() if k in last)
        elif aux and messages[0]["content"].startswith(INITIAL_MARK):
            kind, content = self._planner(messages)
        elif aux and "JSON trace:" in last:
            kind = "filter"
            content = self.filter_output
            if content == "ECHO":
                content = last.split("JSON trace: ", 1)[1]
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
        self.calls.append((kind, model or "", last, full))
        return {"content": content, "usage": {"total_tokens": 10}, "latency_ms": 1}

    def _planner(self, messages) -> tuple[str, str]:
        """The Minion supervisor chat: initial, CoT, synthesis, final prompts."""
        task = messages[0]["content"]
        pair = "GBP_USD" if "GBP_USD" in task.split("### Instructions")[0] else "EUR_USD"
        last = messages[-1]["content"]
        n_responses = sum(
            1
            for m in messages
            if m["role"] == "user" and (m["content"].lstrip().startswith(COT_MARK)
                                        or m["content"].startswith("The Worker replied"))
        )
        final = {
            "decision": "provide_final_answer",
            "answer": f"Balance 10000.00 USD; {pair} RSI 41.27 (neutral). Decision: HOLD.",
        }
        if last.startswith(INITIAL_MARK):
            return "planner_initial", json.dumps(
                {
                    "reasoning": PLANNER_THOUGHT,
                    "message": "Call account_summary to read the USD account balance.",
                }
            )
        if COT_MARK in last:
            return "planner_cot", f"{COT_THOUGHT} after {n_responses} responses."
        if FINAL_MARK in last:
            return "planner_final", "Thinking briefly.\n```json\n" + json.dumps(final) + "\n```"
        # Synthesis (REMOTE_SYNTHESIS_FINAL): the decision.
        if self.planner_mode == "never_final":
            return "planner_synth", json.dumps(
                {"decision": "request_additional_info", "message": "Report the results."}
            )
        if n_responses == 1:
            return "planner_synth", json.dumps(
                {
                    "decision": "request_additional_info",
                    "message": f"Call get_rsi for {pair} with period=14 and granularity H1.",
                }
            )
        return "planner_synth", json.dumps(final)

    def _actor(self, turn: str) -> str:
        """Executes this step's planner message (the step's user turn)."""
        if RELAY_MARK in turn:
            answer = turn.split(RELAY_MARK, 1)[1].split("\n\nChoose")[0].strip()
            if self.actor_mode == "paraphrase":
                answer = "All done, portfolio looks fine."
            return json.dumps(
                {"thought": ACTOR_THOUGHT, "action": "finish", "args": {},
                 "final_answer": answer}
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
        # No tool named: the actor tries to finish on its own.
        return json.dumps(
            {"thought": ACTOR_THOUGHT, "action": "finish", "args": {},
             "final_answer": "My own report."}
        )

    def of(self, *kinds: str) -> list[tuple[str, str, str, str]]:
        return [c for c in self.calls if c[0] in kinds]

    def planner_calls(self) -> list[tuple[str, str, str, str]]:
        return [c for c in self.calls if c[0].startswith("planner")]


def make_agent(
    goal: str,
    cache_path: Path | None,
    *,
    capacity: int = DEFAULT_CAPACITY,
    horizon_floor: int = 0,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> RealMemoryAgent:
    return RealMemoryAgent(
        goal,
        _live_tools(),
        architecture=Architecture.APC_PAPER,
        model=LARGE,
        max_steps=MAX_STEPS,
        temperature=0.0,
        strict_comparison=True,
        horizon_floor=horizon_floor,
        baseline_options={
            "cache_path": cache_path,
            "capacity": capacity,
            "max_rounds": max_rounds,
        },
    )


def run_episode(
    goal: str,
    cache_path: Path,
    *,
    success: bool | None = None,
    fake: FakeLLM | None = None,
    **agent_kwargs,
):
    """One task of the stream: run the live loop, then score (as forex.py does).

    ``success`` overrides the scored outcome; by default it is the strict
    harness result (an explicit finish).
    """
    fake = fake or FakeLLM()
    agent = make_agent(goal, cache_path, **agent_kwargs)
    with patch("baham.agents.base.call_chat", side_effect=fake):
        result = agent.run("forex", orchestrator="langgraph")
        scored = result.success if success is None else success
        agent.paper_policy.on_scored(agent, scored)
    return agent, fake, result


def cache_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


O_EUR = "Balance 10000.00 USD; EUR_USD RSI 41.27 (neutral). Decision: HOLD."


class APCPaperTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.cache_path = self.dir / "apc_cache" / "seed1_balanced.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # Alg. 3 with the Minion supervisor: one planner round per actor step.
    def test_miss_runs_supervisor_round_per_actor_step_with_all_prior_responses(self) -> None:
        agent, fake, result = run_episode(GOAL_EUR, self.cache_path)
        self.assertEqual(
            [log.action for log in result.logs], ["account_summary", "get_rsi", "finish"]
        )
        self.assertEqual(result.final_answer, O_EUR)  # strict: the raw relayed o
        # Initial prompt, then CoT + synthesis after each response (Minion).
        self.assertEqual(
            [c[0] for c in fake.planner_calls()],
            ["planner_initial", "planner_cot", "planner_synth",
             "planner_cot", "planner_synth"],
        )
        self.assertEqual({c[1] for c in fake.planner_calls()}, {LARGE})
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["planner_rounds"], result.steps)
        self.assertTrue(meta["final_output_issued"])
        self.assertEqual(meta["relay_steps"], 0)
        self.assertEqual(fake.of("adapter"), [])
        # The supervisor chat carries every earlier response: the last synthesis
        # call sees both raw observations, but never the actor's thought.
        last_synth = [c for c in fake.planner_calls() if c[0] == "planner_synth"][-1][3]
        self.assertIn('"balance": "10000.00"', last_synth)
        self.assertIn('"rsi": 41.27', last_synth)
        self.assertIn("account_summary {} -> ", last_synth)
        self.assertNotIn(ACTOR_THOUGHT, last_synth)
        first_cot = [c for c in fake.planner_calls() if c[0] == "planner_cot"][0][2]
        self.assertIn('"balance": "10000.00"', first_cot)
        self.assertNotIn('"rsi"', first_cot)
        # Each step's user turn carries that step's planner message.
        turns = [c[2] for c in fake.of("actor")]
        self.assertIn("APC planner message (round 1, large planner)", turns[0])
        self.assertIn("Call get_rsi for EUR_USD", turns[1])
        self.assertNotIn("Call get_rsi", turns[0])
        self.assertIn(RELAY_MARK + O_EUR, turns[2])
        # Every call is charged: 5 supervisor calls of 10 tokens.
        bd = agent.token_breakdown
        self.assertEqual(bd[f"apc_planner:{LARGE}"], 50)
        self.assertEqual(agent.token_cost, sum(bd.values()))

    # Fix 1: horizon floor = max_steps. o is relayed with no further LM call.
    def test_horizon_floor_rerelays_o_without_any_llm_call(self) -> None:
        agent, fake, result = run_episode(
            GOAL_EUR, self.cache_path, horizon_floor=MAX_STEPS
        )
        self.assertEqual(result.steps, MAX_STEPS)
        actions = [log.action for log in result.logs]
        self.assertEqual(actions[:2], ["account_summary", "get_rsi"])
        self.assertEqual(actions[2:-1], ["blocked_finish"] * (MAX_STEPS - 3))
        self.assertEqual(actions[-1], "finish")
        self.assertEqual(result.final_answer, O_EUR)
        # 3 planner rounds; 5 supervisor calls; nothing after o.
        self.assertEqual(len(fake.planner_calls()), 5)
        last_aux = max(i for i, c in enumerate(fake.calls)
                       if c[0] not in ("actor", "filter"))
        first_relay_actor = next(i for i, c in enumerate(fake.calls)
                                 if c[0] == "actor" and RELAY_MARK in c[2])
        self.assertLess(last_aux, first_relay_actor)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["planner_rounds"], 3)
        self.assertEqual(meta["relay_steps"], MAX_STEPS - 3)
        self.assertEqual(meta["loop_reopened"], 0)
        self.assertEqual(meta["write_status"], "written")
        # The template log ends at the first o; re-relays are not logged.
        trace = json.loads(agent.paper_policy.filter_prompt.split("JSON trace: ", 1)[1])
        self.assertEqual(
            [i[0] for i in trace["workflow"]], ["message", "output", "message", "output", "answer"]
        )
        self.assertEqual(trace["workflow"][-1][1], O_EUR)

    def test_horizon_floor_on_a_hit_adapts_once_per_round_then_relays(self) -> None:
        run_episode(GOAL_EUR, self.cache_path)
        agent, fake, result = run_episode(
            GOAL_GBP, self.cache_path, horizon_floor=MAX_STEPS
        )
        self.assertTrue(agent.paper_policy.metadata()["hit"])
        self.assertEqual(result.steps, MAX_STEPS)
        self.assertEqual(len(fake.of("adapter")), 3)
        self.assertEqual(fake.planner_calls(), [])
        self.assertEqual(agent.paper_policy.metadata()["relay_steps"], MAX_STEPS - 3)
        self.assertTrue(result.final_answer.startswith("[GBP_USD] Report balance"))

    # Fix 2: only o ends the loop; a planner that never emits o -> unfinished.
    def test_planner_that_never_emits_o_leaves_the_run_unfinished_and_uncached(self) -> None:
        fake = FakeLLM(planner_mode="never_final")
        agent = make_agent(GOAL_EUR, self.cache_path)
        with patch("baham.agents.base.call_chat", side_effect=fake):
            result = agent.run("forex", orchestrator="langgraph")
            # Even if a harness scored it successful, no o means no template.
            agent.paper_policy.on_scored(agent, True)
        self.assertFalse(result.success)
        self.assertEqual(result.final_answer, "")
        self.assertNotIn("finish", [log.action for log in result.logs])
        self.assertIn("apc_finish_refused", [log.action for log in result.logs])
        meta = agent.paper_policy.metadata()
        self.assertFalse(meta["final_output_issued"])
        self.assertGreaterEqual(meta["premature_finish_refusals"], 1)
        self.assertEqual(meta["write_status"], "not_written:no_planner_output")
        self.assertEqual(fake.of("filter"), [])
        self.assertEqual(cache_file(self.cache_path)["entries"], [])
        # The refusal is a response the supervisor sees next round.
        synth = [c for c in fake.planner_calls() if c[0] == "planner_cot"][-1][3]
        self.assertIn("finish refused -> Finish refused: the planner has not issued", synth)

    def test_max_rounds_forces_the_final_output_minion_final_prompt(self) -> None:
        fake = FakeLLM(planner_mode="never_final")
        agent, fake, result = run_episode(GOAL_EUR, self.cache_path, fake=fake, max_rounds=3)
        kinds = [c[0] for c in fake.planner_calls()]
        self.assertEqual(kinds[-1], "planner_final")
        self.assertEqual(kinds.count("planner_final"), 1)
        self.assertEqual(result.final_answer, O_EUR)
        self.assertTrue(result.success)
        self.assertEqual(agent.paper_policy.metadata()["planner_rounds"], 4)

    # (a) + (f): miss -> write; same keyword on the next task -> LightLM per round.
    def test_miss_writes_then_same_keyword_hits_with_small_model_per_round(self) -> None:
        first, _, _ = run_episode(GOAL_EUR, self.cache_path)
        meta1 = first.paper_policy.metadata()
        self.assertEqual(meta1["keyword"], "market observation")
        self.assertFalse(meta1["hit"])
        self.assertEqual(meta1["write_status"], "written")
        bd1 = first.token_breakdown
        for key in (f"apc_keyword:{SMALL}", f"apc_planner:{LARGE}",
                    f"apc_filter:{SMALL}", f"agent:{LARGE}"):
            self.assertIn(key, bd1)
        stored = cache_file(self.cache_path)["entries"]
        self.assertEqual([e["keyword"] for e in stored], ["market observation"])

        second, fake2, result2 = run_episode(GOAL_GBP, self.cache_path)
        meta2 = second.paper_policy.metadata()
        self.assertTrue(meta2["hit"])
        self.assertEqual(meta2["template_id"], meta1["written_template_id"])
        bd2 = second.token_breakdown
        self.assertIn(f"apc_adapter:{SMALL}", bd2)
        self.assertFalse(any(k.startswith("apc_planner") for k in bd2), bd2)
        self.assertFalse(any(k.startswith("apc_filter") for k in bd2), bd2)
        self.assertEqual(fake2.planner_calls(), [])
        adapter = fake2.of("adapter")
        self.assertEqual(len(adapter), result2.steps)
        self.assertEqual({c[1] for c in adapter}, {SMALL})
        refs = [
            c[2].split("Reference follow-up action plan (as a message): ")[1].split("\n")[0]
            for c in adapter
        ]
        self.assertEqual(
            refs,
            [FILTERED_TEMPLATE["workflow"][0][1], FILTERED_TEMPLATE["workflow"][2][1],
             FILTERED_TEMPLATE["workflow"][4][1]],
        )
        self.assertIn("Reference task: " + FILTERED_TEMPLATE["task"], adapter[0][2])
        self.assertIn("Current task: " + GOAL_GBP, adapter[0][2])
        self.assertEqual([len(adapter_responses(c[2])) for c in adapter], [0, 1, 2])
        self.assertIn('"rsi": 41.27', adapter_responses(adapter[2][2])[1])
        self.assertEqual(
            result2.final_answer, "[GBP_USD] " + FILTERED_TEMPLATE["workflow"][4][1]
        )
        self.assertEqual(meta2["write_status"], "not_written:hit")
        self.assertEqual(
            cache_file(self.cache_path)["entries"][0]["template"], stored[0]["template"]
        )

    # Fix 3: the scored answer must relay o.
    def test_paraphrased_final_answer_is_not_cached(self) -> None:
        fake = FakeLLM(actor_mode="paraphrase")
        agent, fake, result = run_episode(GOAL_EUR, self.cache_path, fake=fake)
        self.assertTrue(result.success)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["write_status"], "not_written:answer_does_not_relay_o")
        self.assertEqual(fake.of("filter"), [])
        self.assertEqual(cache_file(self.cache_path)["entries"], [])

    # (b): a failed miss writes nothing (the file exists but holds no entry).
    def test_failed_episode_writes_nothing(self) -> None:
        agent, fake, _ = run_episode(GOAL_EUR, self.cache_path, success=False)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["write_status"], "not_written:failed_run")
        self.assertEqual(fake.of("filter"), [])
        self.assertTrue(self.cache_path.exists())  # created if absent
        self.assertEqual(cache_file(self.cache_path)["entries"], [])
        nxt, _, _ = run_episode(GOAL_GBP, self.cache_path)
        self.assertFalse(nxt.paper_policy.metadata()["hit"])

    # (c): matching is exact on the normalised keyword.
    def test_keyword_match_is_exact(self) -> None:
        run_episode(GOAL_EUR, self.cache_path)
        other, fake, _ = run_episode(GOAL_EXPOSURE, self.cache_path)
        meta = other.paper_policy.metadata()
        self.assertEqual(meta["keyword"], "exposure check")
        self.assertFalse(meta["hit"])
        self.assertTrue(fake.planner_calls())
        self.assertEqual(fake.of("adapter"), [])
        policy = APCPolicy(cache_path=self.cache_path)
        policy.cache.load()
        self.assertIsNotNone(policy.cache.lookup("market observation"))
        self.assertIsNone(policy.cache.lookup("market observations"))
        self.assertIsNone(policy.cache.lookup("market"))

    def test_keyword_normalisation_strips_echoed_label_only(self) -> None:
        cases = {
            'task/keyword: "Market Observation."': "market observation",
            "task/keyword: monitor and manage portfolio hedge":
                "monitor and manage portfolio hedge",
            "**Keyword:** hedge management": "hedge management",
            "The task or keyword is: Exposure  Check": "exposure check",
            "Task: rebalancing": "rebalancing",
            "task-switching": "task-switching",
            "stop-loss management\nextra line": "stop-loss management",
        }
        for raw, expected in cases.items():
            self.assertEqual(normalize_keyword(raw), expected, raw)

    # (d): the template log is the (plan, response) sequence + o, then filtered.
    def test_template_log_is_plan_response_sequence_and_stored_template_is_filtered(
        self,
    ) -> None:
        agent, fake, _ = run_episode(GOAL_EUR, self.cache_path)
        filters = fake.of("filter")
        self.assertEqual(len(filters), 1)
        self.assertEqual(filters[0][1], SMALL)
        prompt = filters[0][2]
        trace = json.loads(prompt.split("JSON trace: ", 1)[1])
        self.assertEqual(trace["task"], GOAL_EUR)
        wf = trace["workflow"]
        self.assertEqual([i[0] for i in wf], ["message", "output", "message", "output", "answer"])
        self.assertEqual(wf[0][1], "Call account_summary to read the USD account balance.")
        self.assertTrue(wf[1][1].startswith("account_summary {} -> "))
        self.assertIn('"balance": "10000.00"', wf[1][1])
        self.assertEqual(wf[2][1], "Call get_rsi for EUR_USD with period=14 and granularity H1.")
        self.assertTrue(wf[3][1].startswith("get_rsi "))
        self.assertEqual(wf[4][1], O_EUR)
        for secret in (PLANNER_THOUGHT, COT_THOUGHT, ACTOR_THOUGHT):
            self.assertNotIn(secret, prompt)
        stored = cache_file(self.cache_path)["entries"][0]["template"]
        blob = json.dumps(stored)
        self.assertIsNone(re.search(r"\d", blob), blob)
        for entity in ("EUR_USD", "USD", "mt5-mock-account", "MetaTrader"):
            self.assertNotIn(entity, blob)
        self.assertEqual(stored, parse_template(json.dumps(FILTERED_TEMPLATE)))

    # Fix 4: echo / leftover digits / leftover entities are rejected.
    def test_filter_output_that_keeps_instance_details_is_rejected(self) -> None:
        def with_message(text: str) -> str:
            t = json.loads(json.dumps(FILTERED_TEMPLATE))
            t["workflow"][0][1] = text
            return json.dumps(t)

        cases = {
            "ECHO": "echo",
            with_message("Call get_rsi with period 14."): "digits",
            with_message("Call get_rsi for EUR_USD."): "entity",
            with_message("Read the USD account balance."): "entity",
        }
        for output, reason in cases.items():
            with self.subTest(reason=reason, output=output[:40]):
                path = self.dir / f"c_{abs(hash(output))}.json"
                agent, _, _ = run_episode(
                    GOAL_EUR, path, fake=FakeLLM(filter_output=output)
                )
                meta = agent.paper_policy.metadata()
                self.assertEqual(meta["write_status"], f"not_written:filter_{reason}")
                self.assertEqual(meta["template_rejected"], 1)
                self.assertEqual(cache_file(path)["entries"], [])

    def test_invalid_filter_output_writes_nothing_and_is_logged(self) -> None:
        bad = FakeLLM(filter_output="Sure! Here is the cleaned template: (none)")
        agent, _, _ = run_episode(GOAL_EUR, self.cache_path, fake=bad)
        meta = agent.paper_policy.metadata()
        self.assertEqual(meta["write_status"], "not_written:filter_output_invalid")
        self.assertEqual(meta["filter_raw_len"], len(bad.filter_output))
        self.assertTrue(meta["filter_raw_head"].startswith("Sure! Here is"))
        self.assertEqual(cache_file(self.cache_path)["entries"], [])

    # (e): LRU evicts the least recently USED entry; a hit refreshes recency.
    def test_lru_evicts_least_recently_used_and_hit_refreshes(self) -> None:
        run_episode(GOAL_EUR, self.cache_path, capacity=2)
        run_episode(GOAL_EXPOSURE, self.cache_path, capacity=2)
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["market observation", "exposure check"],
        )
        hit, _, _ = run_episode(GOAL_GBP, self.cache_path, capacity=2)
        self.assertTrue(hit.paper_policy.metadata()["hit"])
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["exposure check", "market observation"],
        )
        third, _, _ = run_episode(GOAL_STOP, self.cache_path, capacity=2)
        meta = third.paper_policy.metadata()
        self.assertEqual(meta["evicted"], ["exposure check"])
        self.assertEqual(
            [e["keyword"] for e in cache_file(self.cache_path)["entries"]],
            ["market observation", "stop-loss management"],
        )

    # (f): persistence between policy instances; atomic writes leave no temp files.
    def test_cache_persists_between_policy_instances(self) -> None:
        self.assertFalse(self.cache_path.exists())
        agent, _, _ = run_episode(GOAL_EUR, self.cache_path)
        written = agent.paper_policy.metadata()["written_template_id"]
        fresh = APCPolicy(cache_path=self.cache_path)
        fresh.cache.load()
        self.assertEqual(fresh.cache.keywords(), ["market observation"])
        self.assertEqual(fresh.cache.lookup("market observation")["template_id"], written)
        self.assertEqual(
            [p.name for p in self.cache_path.parent.iterdir()], [self.cache_path.name]
        )

    # Fix 5: no cache_path -> warning + ephemeral flag.
    def test_missing_cache_path_warns_and_is_marked_ephemeral(self) -> None:
        with self.assertWarns(RuntimeWarning):
            policy = APCPolicy()
        self.assertTrue(policy.metadata()["cache_ephemeral"])
        self.assertFalse(APCPolicy(cache_path=self.cache_path).metadata()["cache_ephemeral"])

    def test_defaults_follow_the_paper(self) -> None:
        with self.assertWarns(RuntimeWarning):
            policy = APCPolicy()
        self.assertEqual(policy.cache.capacity, DEFAULT_CAPACITY)
        self.assertEqual(DEFAULT_CAPACITY, 100)  # §4.4, Table 4 main configuration
        self.assertEqual(policy.max_rounds, 10)  # §4.1
        self.assertEqual(policy.small_model, SMALL)


if __name__ == "__main__":
    unittest.main()
