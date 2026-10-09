"""The token-gap decomposition is exact and refuses misaligned traces."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.token_decomposition import build_report, decompose, load_trace


def _write_suite(root: Path, arch: str, tasks: list[tuple[str, list[int]]]) -> None:
    d = root / f"suite__{arch}"
    d.mkdir(parents=True)
    suite_tasks = [
        {
            "task_id": tid,
            "steps": len(costs),
            "token_cost": sum(costs),
            "retrieval_calls": len(costs) // 2,
            "unique_memory_items": len(costs) // 2,
        }
        for tid, costs in tasks
    ]
    flat = [c for _, costs in tasks for c in costs]
    row = {
        "suite_tasks": suite_tasks,
        "step_token_costs": flat,
        "useful_memory_ratio": 0.5,
    }
    (d / "summary.json").write_text(json.dumps([row]), encoding="utf-8")


class DecompositionMathTest(unittest.TestCase):
    def test_step_plus_size_effect_equals_gap_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # ref: more steps, cheaper steps; cmp: fewer steps, pricier steps
            _write_suite(root, "ref", [("a", [100, 100, 100]), ("b", [100, 100])])
            _write_suite(root, "cmp", [("a", [300, 300]), ("b", [300])])
            d = decompose(
                load_trace(root, "suite", "ref"), load_trace(root, "suite", "cmp")
            )
        self.assertEqual(d.token_gap, 900 - 500)
        self.assertAlmostEqual(d.step_effect + d.size_effect, d.token_gap, places=6)
        self.assertLess(d.step_effect, 0)  # ref took more steps
        self.assertGreater(d.size_effect, d.token_gap)  # size effect > 100% of gap
        # shared horizon: task a k=2 -> 200 vs 600; task b k=1 -> 100 vs 300
        self.assertEqual(d.ref_shared_horizon_tokens, 300)
        self.assertEqual(d.cmp_shared_horizon_tokens, 900)

    def test_zero_step_tasks_are_excluded_from_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_suite(root, "ref", [("a", [10, 10]), ("b", [10])])
            _write_suite(root, "cmp", [("a", [20, 20]), ("b", [])])
            d = decompose(
                load_trace(root, "suite", "ref"), load_trace(root, "suite", "cmp")
            )
        self.assertEqual(d.matched_tasks, 1)
        self.assertEqual(d.excluded_tasks, ["b"])

    def test_misaligned_trace_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "suite__bad"
            d.mkdir()
            row = {
                "suite_tasks": [{"task_id": "a", "steps": 3}],
                "step_token_costs": [1, 2],
            }
            (d / "summary.json").write_text(json.dumps([row]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trace(root, "suite", "bad")


class CommittedArtifactTest(unittest.TestCase):
    def test_committed_t1_t18_artifacts_decompose(self) -> None:
        outputs = Path("outputs")
        if not (outputs / "playground_forex_t01_t18__baham" / "summary.json").is_file():
            self.skipTest("committed T1_T18 artifacts not present")
        report = build_report(outputs)
        self.assertEqual(len(report.decompositions), 3)
        for d in report.decompositions:
            self.assertAlmostEqual(
                d.step_effect + d.size_effect, d.token_gap, delta=1.0
            )


if __name__ == "__main__":
    unittest.main()
