"""In-domain Adaptive-RAG classifier training data (Jeong et al. 2024, §3.2, §4.4).

§4.4 trains the classifier on queries from the same datasets as the test
queries but disjoint from them. These tests ENFORCE both halves:

- same distribution: the synthetic observations have the exact JSON shapes the
  real MT5 tools return, and the harness messages match the harness's own text;
- disjoint: no synthetic goal shares an instrument, indicator setting, rule or
  setting-sized number with any T1–T18 goal, and word n-gram overlap with every
  T1–T18 goal stays below a small threshold (only the shared phase scaffolding).
"""

from __future__ import annotations

import json
import random
import re
import unittest
from pathlib import Path
from typing import Any

from baham.agents.base import RealMemoryAgent
from baham.agents.forex import forex_tools
from baham.baselines.adaptive_rag import classifier_query
from baham.baselines.adaptive_rag_training import (
    FAMILIES,
    GRANULARITIES,
    INSTRUMENTS,
    PERIODS,
    Market,
    examples_from_episode,
    generate_episodes,
    FOREX_TOOL_NAMES,
    horizon_blocker,
    unknown_tool,
)
from baham.integrations.metatrader5 import MT5Client

ROOT = Path(__file__).resolve().parents[1]
T1_T18 = ROOT / "data" / "tasks" / "long_horizon_forex.jsonl"

# A generated goal may share at most this fraction of its word 5-grams with
# the T1–T18 goals (the shared "Phase A — / Rule to carry to the end: / Done
# when final_answer restates" scaffolding), and no 8-gram at all.
MAX_5GRAM_OVERLAP = 0.10
FORBIDDEN_NGRAM = 8


def _t_goals() -> list[str]:
    return [
        json.loads(line)["goal"]
        for line in T1_T18.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _grams(text: str, n: int) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _rules(text: str) -> list[str]:
    return [
        r.strip().lower()
        for r in re.findall(r"Rule to carry to the end:\s*(.+?)\.(?:\s|$)", text)
    ]


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?", text))


class DisjointFromT1T18Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.t_goals = _t_goals()
        cls.episodes = generate_episodes(40, seed=0)
        cls.goals = [e.goal for e in cls.episodes]

    def test_t1_t18_file_is_the_evaluation_suite(self) -> None:
        self.assertEqual(len(self.t_goals), 18)

    def test_no_shared_instrument(self) -> None:
        pat = r"\b[A-Z]{3}_[A-Z]{3}\b"
        t_inst = set(re.findall(pat, " ".join(self.t_goals)))
        g_inst = set(re.findall(pat, " ".join(self.goals)))
        self.assertTrue(t_inst)
        self.assertFalse(t_inst & set(INSTRUMENTS))
        self.assertFalse(t_inst & g_inst)
        for ep in self.episodes:
            for step in ep.steps:
                for inst in t_inst:
                    self.assertNotIn(f'"{inst}"', step.observation)

    def test_no_shared_indicator_setting(self) -> None:
        t_text = " ".join(self.t_goals)
        t_periods = {int(p) for p in re.findall(r"period\s*=\s*(\d+)", t_text)}
        t_grans = set(re.findall(r"\b(M\d+|H\d+|D1?|W1)\b", t_text))
        self.assertFalse(t_periods & set(PERIODS))
        self.assertFalse(t_grans & set(GRANULARITIES))
        g_text = " ".join(self.goals)
        g_periods = {int(p) for p in re.findall(r"period=(\d+)", g_text)}
        self.assertTrue(g_periods)
        self.assertFalse(t_periods & g_periods)

    def test_no_shared_rule(self) -> None:
        t_rules = [r for g in self.t_goals for r in _rules(g)]
        self.assertTrue(t_rules)
        g_rules = {r for g in self.goals for r in _rules(g)}
        self.assertTrue(g_rules)
        self.assertFalse(set(t_rules) & g_rules)
        for goal in self.goals:
            for rule in t_rules:
                self.assertNotIn(rule, goal.lower())
        # No T1–T18 rule shares a 4-word phrase with a generated rule.
        t_rule_grams = set().union(*(_grams(r, 4) for r in t_rules))
        for rule in g_rules:
            self.assertFalse(_grams(rule, 4) & t_rule_grams, rule)

    def test_no_shared_setting_sized_number(self) -> None:
        # Numbers >= 10 (periods, counts, thresholds, horizons, values) are
        # disjoint; single digits are structural (phase counts, small sizes).
        t_nums = {n for g in self.t_goals for n in _numbers(g) if float(n) >= 10}
        g_nums = {n for g in self.goals for n in _numbers(g) if float(n) >= 10}
        self.assertTrue(g_nums)
        self.assertFalse(t_nums & g_nums)

    def test_ngram_overlap_is_scaffolding_only(self) -> None:
        t5 = set().union(*(_grams(g, 5) for g in self.t_goals))
        t_long = set().union(*(_grams(g, FORBIDDEN_NGRAM) for g in self.t_goals))
        for goal in self.goals:
            grams = _grams(goal, 5)
            overlap = len(grams & t5) / max(1, len(grams))
            self.assertLessEqual(overlap, MAX_5GRAM_OVERLAP, goal)
            self.assertFalse(_grams(goal, FORBIDDEN_NGRAM) & t_long, goal)

    def test_goals_keep_the_shared_multi_phase_style(self) -> None:
        for goal in self.goals:
            self.assertIn("Phase A — ", goal)
            self.assertIn("Phase B — ", goal)
            self.assertIn("Rule to carry to the end: ", goal)
            self.assertIn("Done when final_answer restates ", goal)


def _shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    if value is None:
        return None
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "str"


class LiveShapeTest(unittest.TestCase):
    """Synthetic payloads have the shapes the real tool code returns."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = MT5Client(mock=True)
        cls.client.create_market_order("EUR_CHF", 10, dry_run=False)
        cls.tools = forex_tools(cls.client, allow_orders=False, max_units=10)
        cls.market = Market(random.Random(7))
        cls.market.open_some_trades(["EUR_CHF"], 1)

    def _real(self, name: str, args: dict[str, Any]) -> Any:
        return json.loads(self.tools[name].fn(args))

    def test_prices_candles_rsi(self) -> None:
        m = self.market
        self.assertEqual(
            _shape(m.pricing(["EUR_CHF"])),
            _shape(self._real("get_prices", {"instruments": "EUR_CHF"})),
        )
        self.assertEqual(
            _shape(m.candles("EUR_CHF", 5, "H4")),
            _shape(
                self._real(
                    "get_candles",
                    {"instrument": "EUR_CHF", "count": 5, "granularity": "H4"},
                )
            ),
        )
        self.assertEqual(
            _shape(m.rsi("EUR_CHF", 9, "H4")),
            _shape(
                self._real(
                    "get_rsi",
                    {"instrument": "EUR_CHF", "period": 9, "granularity": "H4"},
                )
            ),
        )

    def test_book_and_catalog(self) -> None:
        m = self.market
        self.assertEqual(_shape(m.open_trades()), _shape(self._real("open_trades", {})))
        self.assertEqual(
            _shape(m.open_positions()), _shape(self._real("open_positions", {}))
        )
        real_catalog = self._real("list_instruments", {})
        self.assertEqual(_shape(m.list_instruments(["EUR_CHF"])), _shape(real_catalog))

    def test_account_summary_has_live_terminal_fields(self) -> None:
        synthetic = self.market.account_summary()["account"]
        mock = self._real("account_summary", {})["account"]
        # The mock omits the margin fields that the live terminal returns
        # (integrations/metatrader5.py, non-mock branch); synthetic has both.
        self.assertTrue(set(mock) <= set(synthetic))
        self.assertEqual(set(synthetic) - set(mock), {"marginUsed", "marginAvailable"})

    def test_dry_run_order_and_scan(self) -> None:
        m = self.market
        self.assertEqual(
            _shape(m.order("EUR_CHF", 10, dry_run=True)),
            _shape(
                self._real("place_market_order", {"instrument": "EUR_CHF", "units": 10})
            ),
        )
        real_scan = self._real(
            "analyze_pairs_and_trade",
            {"instruments": "EUR_CHF,GBP_CAD", "place_orders": False},
        )
        synthetic_scan = m.analyze(["EUR_CHF", "GBP_CAD"], 9, "H4", place_orders=False)
        self.assertEqual(set(synthetic_scan), set(real_scan))
        self.assertEqual(
            set(synthetic_scan["results"][0]), set(real_scan["results"][0])
        )

    def test_harness_messages_match_the_harness(self) -> None:
        agent = RealMemoryAgent(
            "Watch the desk. Rule to carry to the end: stay flat.",
            {},
            architecture="adaptive_rag",
            max_steps=10,
            horizon_floor=8,
            strict_comparison=True,
        )
        self.assertEqual(agent._horizon_floor_blocker(5, []), horizon_blocker(8, 10, 5))
        # The strict harness keeps the horizon floor and drops every assist.
        strict = RealMemoryAgent(
            "Watch the desk.", {}, architecture="adaptive_rag", strict_comparison=True
        )
        self.assertFalse(strict.harness_steering or strict.policy_rule_assist)
        # Unknown-tool message: the runner lists the forex tools in this order.
        self.assertEqual(list(self.tools), list(FOREX_TOOL_NAMES))
        self.assertEqual(
            unknown_tool("get_quote"),
            f"Unknown tool 'get_quote'. Available: {', '.join(self.tools)}",
        )

    def test_generator_reproduces_the_strict_harness(self) -> None:
        floors_after = 0
        for ep in generate_episodes(10, seed=0):
            self.assertLessEqual(len(ep.steps), ep.max_steps)
            floor = None
            for t, step in enumerate(ep.steps, 1):
                self.assertNotEqual(step.action, "parse_error")  # retried in-step
                self.assertNotIn("Sustained monitoring phase", step.observation)
                if step.action == "horizon_tick":
                    m = re.match(
                        r"Finish refused: the final report is accepted from step "
                        r"(\d+) of (\d+)\. This is step (\d+)\.$",
                        step.observation,
                    )
                    self.assertIsNotNone(m, step.observation)
                    floor = int(m.group(1))
                    self.assertEqual(int(m.group(2)), ep.max_steps)
                    self.assertEqual(int(m.group(3)), t)
                    self.assertLess(t, floor)
                    self.assertEqual(
                        step.observation, horizon_blocker(floor, ep.max_steps, t)
                    )
                if step.action == "finish" and floor is not None:
                    self.assertGreaterEqual(t, floor)
                    floors_after += ep.max_steps > floor
        # Some runs keep finishing accepted for several steps after the floor.
        self.assertGreater(floors_after, 5)
        for ep in generate_episodes(10, seed=0):
            for step in ep.steps:
                self.assertNotIn("Rejected repeated action", step.observation)
                self.assertNotIn("policy rule stored in memory", step.observation)
                self.assertNotIn("Cannot finish yet", step.observation)


class EpisodeLabellingTest(unittest.TestCase):
    """Labels are built exactly as the live policy would see each step."""

    def test_families_horizons_and_late_needs(self) -> None:
        episodes = generate_episodes(6, seed=0)
        self.assertEqual({e.family for e in episodes}, set(FAMILIES))
        lengths = [len(e.steps) for e in episodes]
        self.assertLessEqual(min(lengths), 8)
        self.assertGreaterEqual(max(lengths), 30)
        # Some step needs a fact first observed at least 15 steps earlier.
        found = False
        for ep in episodes:
            for t, step in enumerate(ep.steps):
                for fact in step.needed:
                    first = next(
                        (j for j, s in enumerate(ep.steps) if fact in s.observation),
                        None,
                    )
                    if first is not None and t - first >= 15:
                        found = True
        self.assertTrue(found)

    def test_example_query_and_documents_mirror_the_live_policy(self) -> None:
        ep = generate_episodes(1, seed=0)[0]
        rows = examples_from_episode(ep)
        self.assertEqual(len(rows), len(ep.steps))
        self.assertEqual(rows[0].text, f"Step 1/{ep.max_steps}\n{ep.goal}")
        for t in range(2, len(ep.steps) + 1):
            latest = ep.steps[t - 2]
            self.assertEqual(
                rows[t - 1].text,
                classifier_query(
                    t, ep.max_steps, ep.goal, latest.observation, latest.thought
                ),
            )
            self.assertTrue(latest.thought or latest.action == "parse_error")
            self.assertEqual(rows[t - 1].needed, ep.steps[t - 1].needed)
        self.assertEqual(rows[0].base_task_id, ep.family)

    def test_needs_already_in_context_are_label_a(self) -> None:
        for ep in generate_episodes(3, seed=1):
            for t, (row, step) in enumerate(zip(examples_from_episode(ep), ep.steps)):
                context = row.text
                if all(f in context for f in step.needed):
                    self.assertEqual(row.label, "A")
                else:
                    self.assertIn(row.label, ("B", "C"))
                    if row.source.startswith("fallback"):
                        expected = "B" if len(step.needed) == 1 else "C"
                        self.assertEqual(row.label, expected)


if __name__ == "__main__":
    unittest.main()
