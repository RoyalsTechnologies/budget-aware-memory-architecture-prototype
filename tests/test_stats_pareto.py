"""Paired cluster bootstrap and Pareto front behave correctly."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from baham.pareto_report import build_pareto
from baham.stats import cluster_means, paired_bootstrap, paired_difference, pareto_front


class ParetoFrontTest(unittest.TestCase):
    def test_dominated_points_are_excluded(self) -> None:
        pts = {
            "cheap_good": (100.0, 0.9),
            "pricey_better": (500.0, 0.99),
            "dominated": (600.0, 0.8),  # costs more, worse than cheap_good
        }
        self.assertEqual(pareto_front(pts), {"cheap_good", "pricey_better"})

    def test_ties_are_all_non_dominated(self) -> None:
        pts = {"a": (1.0, 0.5), "b": (1.0, 0.5)}
        self.assertEqual(pareto_front(pts), {"a", "b"})


class BootstrapTest(unittest.TestCase):
    def test_cluster_means_keep_only_shared_clusters(self) -> None:
        rows = [
            {"g": "x", "c": 1, "v": 1.0},
            {"g": "x", "c": 1, "v": 3.0},
            {"g": "x", "c": 2, "v": 5.0},
            {"g": "y", "c": 1, "v": 0.0},  # y has no cluster 2
        ]
        order, per = cluster_means(
            rows,
            group_key=lambda r: r["g"],
            cluster_key=lambda r: r["c"],
            metric=lambda r: r["v"],
        )
        self.assertEqual(order, [1])
        self.assertEqual(per["x"], [2.0])
        self.assertEqual(per["y"], [0.0])

    def test_bootstrap_is_deterministic_and_paired(self) -> None:
        per = {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]}
        d1, m1 = paired_bootstrap(per, replicates=50, seed=7)
        d2, m2 = paired_bootstrap(per, replicates=50, seed=7)
        self.assertEqual(d1, d2)
        self.assertEqual(m1, m2)
        # identical groups + same draws -> identical replicate means (paired)
        self.assertEqual(m1["a"], m1["b"])

    def test_paired_difference_of_identical_series_is_exactly_zero(self) -> None:
        a = [0.2, 0.4, 0.9]
        draws, _ = paired_bootstrap({"a": a}, replicates=30, seed=1)
        diff = paired_difference(a, a, draws)
        self.assertEqual((diff.mean, diff.low, diff.high), (0.0, 0.0, 0.0))

    def test_constant_shift_is_recovered_with_tight_interval(self) -> None:
        a = [1.0, 5.0, 2.0, 8.0, 3.0]
        b = [x - 0.5 for x in a]
        draws, _ = paired_bootstrap({"a": a}, replicates=200, seed=3)
        diff = paired_difference(a, b, draws)
        self.assertAlmostEqual(diff.mean, 0.5)
        self.assertAlmostEqual(diff.low, 0.5)
        self.assertAlmostEqual(diff.high, 0.5)


class ParetoReportTest(unittest.TestCase):
    def _write_rows(self, path: Path) -> None:
        fields = [
            "architecture",
            "budget_regime",
            "task_id",
            "seed",
            "horizon",
            "success",
            "delayed_recall",
            "token_cost",
        ]
        rows = []
        for task in range(6):
            for regime in ("strict", "balanced"):
                rows.append(
                    ["baham_hybrid", regime, f"t{task}", 0, 8, 1.0, 1.0, 100 + task]
                )
                rows.append(
                    ["full_context", regime, f"t{task}", 0, 8, 1.0, 1.0, 900 + task]
                )
                rows.append(
                    ["fixed_rag", regime, f"t{task}", 0, 8, 1.0, 1.0, 500 + task]
                )
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(fields)
            w.writerows(rows)

    def test_cheaper_equal_quality_dominates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._write_rows(d / "rows.csv")
            report = build_pareto(d, replicates=100, seed=0)
        by = {p.architecture: p for p in report.points}
        self.assertTrue(by["baham_hybrid"].on_front_success)
        self.assertFalse(
            by["full_context"].on_front_success
        )  # same quality, costs more
        self.assertEqual(by["baham_hybrid"].p_frontier_success, 1.0)
        fc = next(c for c in report.contrasts if c.comparator == "full_context")
        self.assertAlmostEqual(fc.d_tokens.mean, -800.0)
        self.assertLess(fc.d_tokens.high, 0)  # interval excludes zero


if __name__ == "__main__":
    unittest.main()
