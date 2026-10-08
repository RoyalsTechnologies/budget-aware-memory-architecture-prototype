"""RQ2 matched knockouts: each removal is real, and the summary is comparable."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baham.ablation import (
    ABLATION_ARCHITECTURES,
    INTACT,
    KNOCKOUTS,
    evaluate_ablations,
    run_knockout_episode,
)
from baham.budgets import get_budget
from baham.models import Architecture, BudgetRegime, TaskStep
from baham.rl.tasks import make_delayed_recall_task


class KnockoutMechanismTest(unittest.TestCase):
    def test_each_knockout_removes_only_its_component(self) -> None:
        regime = BudgetRegime.STRICT
        budget = get_budget(regime)
        task = make_delayed_recall_task(task_id="knockout_mech", horizon=8, seed=3)
        # A plan-bearing final step so the cache can fill when it is enabled.
        task.steps[-1] = TaskStep(
            need="cache the workflow plan",
            required_facts=task.steps[-1].required_facts,
            observable_text="step plan. Evidence observed: plan matrix ready.",
        )

        rows = {
            architecture: run_knockout_episode(task, architecture, regime)
            for architecture in ABLATION_ARCHITECTURES
        }
        intact = rows[INTACT]
        self.assertGreaterEqual(intact.horizon, budget.max_archive_items)
        self.assertTrue(intact.fact_index_present)
        self.assertGreater(intact.archive_items, 0)
        self.assertGreater(intact.plan_cache_items, 0)

        self.assertFalse(rows[Architecture.BAHAM_NO_SEMANTIC].fact_index_present)
        self.assertEqual(rows[Architecture.BAHAM_NO_ARCHIVE].archive_items, 0)
        self.assertEqual(rows[Architecture.BAHAM_NO_PLAN_CACHE].plan_cache_items, 0)
        # The controller knockout still maintains the fact index; it changes packing.
        self.assertTrue(rows[Architecture.BAHAM_NO_CONTROLLER].fact_index_present)
        self.assertGreater(
            rows[Architecture.BAHAM_NO_CONTROLLER].token_cost,
            intact.token_cost,
        )

    def test_semantic_knockout_drops_delayed_recall_when_the_index_is_the_pack(
        self,
    ) -> None:
        # The fact index is the recall lever at short horizons: at horizon 8 the
        # retained episodic items do not yet cover the early facts, so removing
        # the index drops delayed recall. (At horizon 32 the episodic tier alone
        # still covers them, which is why the aggregate recall loss in
        # Table tab:knockout is concentrated at the shorter horizons.)
        task = make_delayed_recall_task(task_id="recall_lever", horizon=8, seed=9)
        intact = run_knockout_episode(task, INTACT, BudgetRegime.BALANCED)
        blinded = run_knockout_episode(
            task, Architecture.BAHAM_NO_SEMANTIC, BudgetRegime.BALANCED
        )
        self.assertEqual(intact.delayed_recall, 1.0)
        self.assertLess(blinded.delayed_recall, intact.delayed_recall)


class KnockoutSummaryTest(unittest.TestCase):
    def test_evaluate_ablations_writes_matched_deltas(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "rq2"
            result = evaluate_ablations(
                out=out,
                n_tasks=2,
                horizons=(8,),
                regimes=[BudgetRegime.BALANCED],
                seed=0,
                held_out_offset=50_000,
            )
            self.assertEqual(
                [item.architecture for item in result.summaries],
                [architecture.value for architecture in ABLATION_ARCHITECTURES],
            )
            intact = result.summaries[0]
            self.assertEqual(intact.architecture, INTACT.value)
            self.assertEqual(intact.delta_delayed_recall, 0.0)
            self.assertEqual(intact.delta_tokens, 0.0)
            self.assertEqual(intact.n, 2)
            names = {item.architecture for item in result.summaries}
            self.assertTrue(
                all(architecture.value in names for architecture in KNOCKOUTS)
            )

            payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["kind"], "baham_rq2_knockout_eval_v1")
            self.assertEqual(payload["reference"], "baham_utility")
            self.assertEqual(len(payload["summaries"]), 5)
            self.assertTrue((out / "rows.csv").is_file())
            self.assertTrue((out / "manifest.json").is_file())

            plan = next(
                item
                for item in result.summaries
                if item.architecture == Architecture.BAHAM_NO_PLAN_CACHE.value
            )
            self.assertEqual(plan.mean_plan_cache_items, 0.0)
            self.assertGreater(intact.mean_plan_cache_items, 0.0)

    def test_manuscript_knockout_means(self) -> None:
        """Lock Table tab:knockout to the delayed-recall store runner."""
        with TemporaryDirectory() as tmp:
            result = evaluate_ablations(
                out=Path(tmp) / "rq2",
                n_tasks=12,
                horizons=(8, 16, 32),
                seed=0,
                held_out_offset=10_000,
            )
            by_name = {item.architecture: item for item in result.summaries}
            expected = {
                "baham_utility": (1.0, 21.777778),
                "baham_no_controller": (0.666667, 1196.888889),
                "baham_no_semantic": (0.666667, 9.444444),
                "baham_no_plan_cache": (1.0, 21.777778),
                "baham_no_archive": (1.0, 22.111111),
            }
            for name, (recall, tokens) in expected.items():
                row = by_name[name]
                self.assertAlmostEqual(row.mean_delayed_recall, recall, places=5)
                self.assertAlmostEqual(row.mean_tokens, tokens, places=5)
                self.assertEqual(row.n, 36)
            horizon32 = {item.architecture: item for item in result.by_horizon["32"]}
            # The fact-index knockout drops recall at horizons 8 and 16, but by
            # horizon 32 the retained episodic items still cover the early facts,
            # so delayed recall returns to 1.0 at the longest horizon tested.
            self.assertAlmostEqual(
                horizon32["baham_no_semantic"].mean_delayed_recall, 1.0, places=5
            )
            self.assertAlmostEqual(
                horizon32["baham_no_controller"].mean_tokens, 2306.333333, places=5
            )
            self.assertAlmostEqual(
                horizon32["baham_no_archive"].mean_delayed_recall, 1.0, places=5
            )
            self.assertEqual(horizon32["baham_utility"].mean_archive_items, 18.0)
            self.assertEqual(horizon32["baham_no_archive"].mean_archive_items, 0.0)


if __name__ == "__main__":
    unittest.main()
