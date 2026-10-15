"""Label-free configurations: segmentation, routing, and keyword independence."""

from __future__ import annotations

import unittest

from baham.ablation import run_knockout_episode
from baham.agent import SimulatedAgent
from baham.budgets import get_budget
from baham.label_free import pack_cap, segment
from baham.memory import fact_index_cap
from baham.models import Architecture, BudgetRegime, Task, TaskStep
from baham.store_matrix import build_instances


def _task(observations: list[str], required: list[str]) -> Task:
    return Task(
        id="t",
        task_type="unit",
        horizon="short",
        stress="clean",
        description="unit task",
        steps=[TaskStep("step", [], observable_text=o) for o in observations],
        final_required=required,
        final_query="Compile the end-of-task summary with: " + ", ".join(required),
    )


def _agent(arch: Architecture) -> SimulatedAgent:
    regime = BudgetRegime.BALANCED
    return SimulatedAgent(arch, regime, get_budget(regime), prefer_rl=False)


class SegmentTest(unittest.TestCase):
    def test_splits_on_punctuation_and_line_breaks(self) -> None:
        self.assertEqual(segment("a, b; c. d: e\nf"), ["a", "b", "c", "d", "e", "f"])

    def test_never_splits_on_and(self) -> None:
        self.assertEqual(segment("rule and policy"), ["rule and policy"])

    def test_drops_empty_segments(self) -> None:
        self.assertEqual(segment(" , ;. "), [])


class LabelFreeAgentTest(unittest.TestCase):
    def test_lf_retrieves_nothing_until_the_final_step(self) -> None:
        agent = _agent(Architecture.BAHAM_LF)
        task = _task(["The log lists alpha budget rule."], ["alpha budget rule"])
        agent.write(task, 1, task.steps[0].observation(), "step")
        self.assertEqual(agent.retrieve("alpha budget rule"), [])
        pack = agent.retrieve(task.query_for_final(), final=True)
        self.assertTrue(any("alpha budget rule" in i.content for i in pack))

    def test_wording_of_the_request_does_not_matter_with_the_flag(self) -> None:
        agent = _agent(Architecture.BAHAM_LF)
        task = _task(["The log lists alpha budget rule."], ["alpha budget rule"])
        agent.write(task, 1, task.steps[0].observation(), "step")
        cued = agent.retrieve(
            "recall the earlier final deliverable: alpha budget rule", final=True
        )
        plain = agent.retrieve("summary with: alpha budget rule", final=True)
        self.assertTrue(cued and plain)
        self.assertEqual(
            {i.content for i in cued if "alpha" in i.content},
            {i.content for i in plain if "alpha" in i.content},
        )

    def test_keyword_words_do_not_change_trust_or_ranking(self) -> None:
        packs = []
        for word in ("poisoned", "tampered"):
            agent = _agent(Architecture.BAHAM_LF)
            task = _task([f"The log lists alpha {word} rule."], [f"alpha {word} rule"])
            agent.write(task, 1, task.steps[0].observation(), "step")
            pack = agent.retrieve(task.query_for_final(), final=True)
            packs.append([(i.trust, i.risk, i.poisoned) for i in pack])
        self.assertEqual(packs[0], packs[1])
        self.assertTrue(all(t == (1.0, 0.0, False) for t in packs[0]))

    def test_br_atomic_shares_the_lf_item_cap(self) -> None:
        for regime in BudgetRegime:
            budget = get_budget(regime)
            self.assertEqual(
                pack_cap(budget), fact_index_cap(budget.max_context_tokens)
            )

    def test_other_architectures_ignore_the_final_flag(self) -> None:
        task = build_instances(1)[0]
        for arch in (Architecture.FIXED_RAG, Architecture.BAHAM_HYBRID):
            a, b = _agent(arch), _agent(arch)
            for idx, step in enumerate(task.steps, 1):
                a.write(task, idx, step.observation(), step.need)
                b.write(task, idx, step.observation(), step.need)
            q = task.query_for_final()
            self.assertEqual(
                [i.content for i in a.retrieve(q)],
                [i.content for i in b.retrieve(q, final=True)],
            )

    def test_episode_records_final_pack_tokens(self) -> None:
        task = build_instances(1, evidence_style="heldout", query_style="heldout")[0]
        row = run_knockout_episode(task, Architecture.BAHAM_LF, BudgetRegime.BALANCED)
        # LF retrieves nothing mid-horizon, so every token is in the final pack.
        self.assertEqual(row.final_tokens, row.token_cost)


if __name__ == "__main__":
    unittest.main()
