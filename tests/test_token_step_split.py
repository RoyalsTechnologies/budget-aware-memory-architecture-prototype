import unittest

from baham.coding_evaluation import CodingEvalRow, aggregate_by_architecture
from baham.costing import (
    annotate_token_step_split,
    decompose_run_tokens,
    mean_tokens_per_step,
    shared_horizon_steps,
    tokens_at_horizon,
)


def _row(**overrides) -> CodingEvalRow:
    defaults = dict(
        task_id="t",
        architecture="baham",
        budget_regime="balanced",
        stress="clean",
        seed=0,
        variant_id="base",
        horizon_steps=7,
        delayed_recall_gap=6,
        delayed_recall_success=1.0,
        success=1.0,
        token_cost=10430,
        retrieval_calls=0,
        latency_ms=0.0,
        retrieval_precision=0.0,
        useful_memory_ratio=0.0,
        redundant_context_ratio=0.0,
        plan_consistency=1.0,
        robustness=1.0,
        cost_normalized_success=0.0001,
        score=1.0,
        checks_passed=1,
        checks_total=1,
        tests_passed=None,
        horizon_utilization=0.14,
    )
    defaults.update(overrides)
    return CodingEvalRow(**defaults)


class TokenStepSplitTests(unittest.TestCase):
    def test_mean_tokens_per_step_splits_cost_from_horizon(self) -> None:
        self.assertEqual(mean_tokens_per_step(10430, 7), 1490.0)
        self.assertEqual(mean_tokens_per_step(27763, 10), 2776.3)
        self.assertEqual(mean_tokens_per_step(100, 0), 100.0)

    def test_shared_horizon_is_shortest_completed_run(self) -> None:
        self.assertEqual(shared_horizon_steps([7, 8, 10, 10]), 7)
        self.assertEqual(shared_horizon_steps([0, 5]), 5)
        self.assertEqual(shared_horizon_steps([]), 0)

    def test_tokens_at_horizon_needs_a_trace(self) -> None:
        self.assertEqual(tokens_at_horizon([100, 200, 300], 2), 300)
        self.assertEqual(tokens_at_horizon("[100, 200, 300]", 2), 300)
        self.assertIsNone(tokens_at_horizon(None, 2))
        self.assertIsNone(tokens_at_horizon([], 2))

    def test_decompose_without_trace_leaves_prefix_none(self) -> None:
        split = decompose_run_tokens(token_cost=20504, steps=8, shared_horizon=7)
        self.assertEqual(split["mean_tokens_per_step"], 2563.0)
        self.assertEqual(split["extra_steps"], 1)
        self.assertIsNone(split["tokens_at_shared_horizon"])
        self.assertIsNone(split["tail_tokens"])

    def test_decompose_with_trace_separates_tail(self) -> None:
        split = decompose_run_tokens(
            token_cost=1000,
            steps=4,
            step_token_costs=[200, 250, 250, 300],
            shared_horizon=2,
        )
        self.assertEqual(split["tokens_at_shared_horizon"], 450)
        self.assertEqual(split["tail_tokens"], 550)
        self.assertEqual(split["extra_steps"], 2)
        self.assertEqual(split["mean_tokens_per_step"], 250.0)

    def test_annotate_eval_rows_uses_matched_cell_horizon(self) -> None:
        rows = annotate_token_step_split(
            [
                _row(
                    architecture="baham",
                    horizon_steps=7,
                    token_cost=700,
                    step_token_costs=[100] * 7,
                ),
                _row(
                    architecture="hiagent",
                    horizon_steps=10,
                    token_cost=1300,
                    step_token_costs=[100] * 10,
                ),
            ]
        )
        by_arch = {r.architecture: r for r in rows}
        self.assertEqual(by_arch["baham"].shared_horizon_steps, 7)
        self.assertEqual(by_arch["hiagent"].shared_horizon_steps, 7)
        self.assertEqual(by_arch["baham"].tokens_at_shared_horizon, 700)
        self.assertEqual(by_arch["hiagent"].tokens_at_shared_horizon, 700)
        self.assertEqual(by_arch["baham"].tail_tokens, 0)
        self.assertEqual(by_arch["hiagent"].tail_tokens, 600)
        self.assertEqual(by_arch["hiagent"].extra_steps, 3)
        self.assertEqual(by_arch["baham"].mean_tokens_per_step, 100.0)

    def test_aggregate_reports_the_split(self) -> None:
        rows = annotate_token_step_split(
            [
                _row(
                    architecture="baham",
                    horizon_steps=7,
                    token_cost=700,
                    step_token_costs=[100] * 7,
                ),
                _row(
                    architecture="hiagent",
                    horizon_steps=10,
                    token_cost=1300,
                    step_token_costs=[100] * 10,
                ),
            ]
        )
        agg = aggregate_by_architecture(rows)
        self.assertEqual(agg["baham"]["mean_tokens_per_step"], 100.0)
        self.assertEqual(agg["hiagent"]["mean_tokens_at_shared_horizon"], 700.0)
        self.assertEqual(agg["hiagent"]["mean_tail_tokens"], 600.0)
        self.assertEqual(agg["hiagent"]["mean_extra_steps"], 3.0)


class DashboardTokenStepSplitTests(unittest.TestCase):
    def test_shared_horizon_prefers_annotated_field(self) -> None:
        from baham.web.app import _shared_horizon_from_rows

        rows = [
            {"shared_horizon_steps": 7, "horizon_steps": 7},
            {"shared_horizon_steps": 7, "horizon_steps": 10},
        ]
        self.assertEqual(_shared_horizon_from_rows(rows), 7)

    def test_aggregate_exposes_split_fields(self) -> None:
        from baham.web.app import _aggregate

        rows = [
            {
                "architecture": "BA-HAM",
                "task_id": "step50_live",
                "seed": 0,
                "budget_regime": "balanced",
                "success": 1.0,
                "delayed_recall_success": 1.0,
                "delayed_recall_measured": 1,
                "token_cost": 700,
                "robustness": 1.0,
                "cost_normalized_success": 0.001,
                "horizon_steps": 7,
                "step_token_costs": [100] * 7,
            },
            {
                "architecture": "HiAgent",
                "task_id": "step50_live",
                "seed": 0,
                "budget_regime": "balanced",
                "success": 1.0,
                "delayed_recall_success": 1.0,
                "delayed_recall_measured": 1,
                "token_cost": 1300,
                "robustness": 1.0,
                "cost_normalized_success": 0.0007,
                "horizon_steps": 10,
                "step_token_costs": [100] * 10,
            },
        ]
        from baham.costing import annotate_token_step_split as annotate

        annotated = annotate(rows)
        agg = {r["architecture"]: r for r in _aggregate(annotated, "architecture")}
        self.assertEqual(agg["BA-HAM"]["mean_tokens_per_step"], 100.0)
        self.assertEqual(agg["HiAgent"]["mean_tokens_at_shared_horizon"], 700.0)
        self.assertEqual(agg["HiAgent"]["mean_tail_tokens"], 600.0)
        self.assertEqual(agg["HiAgent"]["mean_extra_steps"], 3.0)


if __name__ == "__main__":
    unittest.main()
