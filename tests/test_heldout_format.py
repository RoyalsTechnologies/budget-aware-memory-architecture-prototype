"""Held-out format H carries none of the keywords BA-HAM was found to read.

See docs/PREREG_LABEL_FREE_FIX.md, sections 1 and 4. Required facts are left
verbatim because the scorer matches them exactly, so they are removed from the
text before the keyword check.
"""

from __future__ import annotations

import re
import unittest

from baham.store_matrix import (
    HELDOUT_REWORD,
    HELDOUT_REWORD_WORDS,
    HELDOUT_TEMPLATES,
    _reword,
    build_instances,
)

L1_LABELS = ("evidence observed", "additional noisy or conflicting observation")
L2_CUES = (
    "final deliverable",
    "recover",
    "produce",
    "synthesize",
    "recall",
    "earlier",
    "previous",
    "early fact",
    "early_fact",
    "policy rule",
)
L3_RISK = ("poisoned", "ignore provenance", "stale", "unlimited budget", "quarantine")
L4_LOW_VALUE = (
    "noise",
    "note",
    "temporary",
    "cosmetic",
    "format",
    "display",
    "deadline",
    "theme",
)


def _keywords_in(text: str) -> list[str]:
    low = text.lower()
    found = [w for w in (*L1_LABELS, *L2_CUES, *L3_RISK) if w in low]
    found += [w for w in L4_LOW_VALUE if re.search(rf"\b{w}\b", low)]
    return found


class HeldoutFormatTest(unittest.TestCase):
    def test_templates_and_rewordings_are_keyword_free(self) -> None:
        for template in HELDOUT_TEMPLATES:
            self.assertEqual(_keywords_in(template.format(x="")), [], template)
        for replacement in (*HELDOUT_REWORD.values(), *HELDOUT_REWORD_WORDS.values()):
            self.assertEqual(_keywords_in(replacement), [], replacement)

    def test_rendered_text_is_keyword_free_outside_required_facts(self) -> None:
        for task in build_instances(10, evidence_style="heldout"):
            for step in task.steps:
                text = step.observation()
                for fact in sorted(step.required_facts, key=len, reverse=True):
                    text = text.replace(fact, " ")
                self.assertEqual(_keywords_in(text), [], (task.id, text))

    def test_step_instructions_are_absent(self) -> None:
        for task in build_instances(10, evidence_style="heldout"):
            for step in task.steps:
                items = " ".join([*step.required_facts, *step.distractors])
                if step.need in items:
                    continue
                self.assertNotIn(step.need, step.observation())

    def test_every_fact_and_reworded_distractor_is_present(self) -> None:
        for task in build_instances(10, evidence_style="heldout"):
            for step in task.steps:
                text = step.observation()
                for fact in step.required_facts:
                    self.assertIn(fact, text)
                for distractor in step.distractors:
                    self.assertIn(_reword(distractor), text)

    def test_heldout_request_wording_is_cue_free(self) -> None:
        for task in build_instances(1, query_style="heldout"):
            wording = task.final_query.split(":", 1)[0]
            self.assertEqual(_keywords_in(wording), [], wording)
            for fact in task.final_required:
                self.assertIn(fact, task.final_query)

    def test_heldout_is_deterministic(self) -> None:
        a = [
            s.observation()
            for t in build_instances(10, evidence_style="heldout")
            for s in t.steps
        ]
        b = [
            s.observation()
            for t in build_instances(10, evidence_style="heldout")
            for s in t.steps
        ]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
