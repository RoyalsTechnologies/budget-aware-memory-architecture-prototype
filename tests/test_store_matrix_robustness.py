"""Robustness conditions remove the benchmark's evidence labels and recall cues."""

from __future__ import annotations

import unittest

from baham.memory import EVIDENCE_MARKER, NOISE_MARKER
from baham.store_matrix import build_instances

RECALL_CUES = (
    "final deliverable",
    "recover",
    "produce",
    "synthesize",
    "recall",
    "earlier",
    "previous",
    "early fact",
    "early_fact",
)


class StoreMatrixRobustnessTest(unittest.TestCase):
    def test_default_is_the_reported_condition(self) -> None:
        a = build_instances(2)
        b = build_instances(2, evidence_style="marked", query_style="cued")
        self.assertEqual(
            [(t.id, t.final_query, [s.observation() for s in t.steps]) for t in a],
            [(t.id, t.final_query, [s.observation() for s in t.steps]) for t in b],
        )

    def test_unmarked_drops_labels_but_keeps_every_item(self) -> None:
        for task in build_instances(2, evidence_style="unmarked"):
            for step in task.steps:
                text = step.observation()
                self.assertNotIn(EVIDENCE_MARKER, text)
                self.assertNotIn(NOISE_MARKER, text)
                for item in (*step.required_facts, *step.distractors):
                    self.assertIn(item, text)

    def test_unmarked_mixing_is_deterministic(self) -> None:
        first = [
            s.observation()
            for t in build_instances(2, evidence_style="unmarked")
            for s in t.steps
        ]
        second = [
            s.observation()
            for t in build_instances(2, evidence_style="unmarked")
            for s in t.steps
        ]
        self.assertEqual(first, second)

    def test_neutral_wording_carries_no_recall_cue(self) -> None:
        for task in build_instances(1, query_style="neutral"):
            wording = task.final_query.split(":", 1)[0].lower()
            self.assertFalse(any(cue in wording for cue in RECALL_CUES), wording)
            for fact in task.final_required:
                self.assertIn(fact, task.final_query)

    def test_unknown_style_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_instances(1, evidence_style="hidden")
        with self.assertRaises(ValueError):
            build_instances(1, query_style="plain")


if __name__ == "__main__":
    unittest.main()
