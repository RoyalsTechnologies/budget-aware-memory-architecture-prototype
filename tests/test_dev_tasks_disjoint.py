"""BA-HAM development tasks must be disjoint from the T1-T18 evaluation suite.

BA-HAM is developed on data/tasks/dev_forex.jsonl only; tuning on T1-T18 would
invalidate a later confirmatory run. This test fails if the development tasks
share an instrument, a rule, a number of 10 or more, or long phrasing with any
evaluation task.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIR = re.compile(r"\b[A-Z]{3}_[A-Z]{3}\b")


def load(name: str) -> list[dict]:
    path = ROOT / "data" / "tasks" / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rule(goal: str) -> str:
    m = re.search(r"Rule to carry to the end:\s*([^\n]+)", goal)
    return m.group(1).strip().lower() if m else ""


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


SCAFFOLD = ngrams(
    "Forex Portfolio Manager. Call finish only when every phase is done. "
    "Phase A Portfolio baseline: account_summary. Record balance and currency. "
    "Do not place an order. Rule to carry to the end: Done when final_answer "
    "restates balance and currency",
    5,
)


class DevTasksDisjointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dev = load("dev_forex.jsonl")
        self.eval = load("long_horizon_forex.jsonl")

    def test_ids_do_not_overlap(self):
        self.assertFalse({t["task_id"] for t in self.dev} & {t["task_id"] for t in self.eval})

    def test_no_shared_instrument(self):
        eval_pairs = {p for t in self.eval for p in PAIR.findall(t["goal"])}
        dev_pairs = {p for t in self.dev for p in PAIR.findall(t["goal"])}
        self.assertFalse(dev_pairs & eval_pairs, dev_pairs & eval_pairs)

    def test_no_shared_rule_or_large_number(self):
        eval_rules = {rule(t["goal"]) for t in self.eval}
        eval_numbers = {n for t in self.eval for n in re.findall(r"\b\d{2,}\b", t["goal"])}
        for t in self.dev:
            self.assertNotIn(rule(t["goal"]), eval_rules)
            shared = set(re.findall(r"\b\d{2,}\b", t["goal"])) & eval_numbers
            # horizon numbers are protocol, not content
            self.assertFalse(shared - {"14"}, (t["task_id"], shared))

    def test_little_shared_phrasing_beyond_the_scaffold(self):
        eval_grams = set().union(*(ngrams(t["goal"], 5) for t in self.eval)) - SCAFFOLD
        for t in self.dev:
            grams = ngrams(t["goal"], 5) - SCAFFOLD
            overlap = len(grams & eval_grams) / max(1, len(grams))
            self.assertLess(overlap, 0.10, (t["task_id"], overlap))


if __name__ == "__main__":
    unittest.main()
