"""The pre-registered analysis applies its fixed verdict rules correctly."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.prereg_analysis import analyze


def _row(
    task: str, seed: int, arch: str, *, success: float, tokens: int, error: str = ""
) -> dict:
    return {
        "task_id": task,
        "seed": seed,
        "architecture": arch,
        "success": success,
        "delayed_recall_success": success,
        "token_cost": tokens,
        "mean_tokens_per_step": tokens / 4,
        "error": error,
    }


def _arm(dir_: Path, name: str, rows: list[dict]) -> Path:
    d = dir_ / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    return d


def _rows(
    baham_tokens: int, rag_tokens: int, *, n: int = 8, error_at: int | None = None
):
    rows = []
    for t in range(n):
        for s in (0, 1, 2):
            # small instance-level jitter so intervals are non-degenerate
            j = (t * 7 + s * 3) % 5
            rows.append(
                _row(f"t{t:02d}", s, "baham", success=1.0, tokens=baham_tokens + j)
            )
            err = (
                "HTTP 503"
                if (error_at is not None and t == error_at and s == 0)
                else ""
            )
            rows.append(
                _row(
                    f"t{t:02d}",
                    s,
                    "fixed_rag",
                    success=1.0,
                    tokens=rag_tokens + j,
                    error=err,
                )
            )
    return rows


class PreregTest(unittest.TestCase):
    def test_headline_holds_and_steering_is_robust(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            on = _arm(root, "steering_on", _rows(100, 500))
            off = _arm(root, "steering_off", _rows(110, 520, error_at=3))
            r = analyze({"steering_on": on, "steering_off": off}, replicates=300)
        self.assertEqual(r.instances_total, 24)
        self.assertEqual(r.instances_excluded, 1)  # listwise: one errored cell
        self.assertEqual(r.instances_used, 23)
        for c in r.contrasts:
            self.assertTrue(c.h1_cost_supported, c)
            self.assertTrue(c.h2_noninferior, c)
        self.assertEqual(len(r.steering), 1)
        self.assertFalse(r.steering[0].sign_flip_tokens)
        self.assertFalse(r.steering[0].sign_flip_success)

    def test_steering_dependent_ranking_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            on = _arm(root, "steering_on", _rows(100, 500))  # BA-HAM cheaper
            off = _arm(root, "steering_off", _rows(900, 500))  # BA-HAM pricier
            r = analyze({"steering_on": on, "steering_off": off}, replicates=300)
        self.assertTrue(r.steering[0].sign_flip_tokens)
        off_c = next(c for c in r.contrasts if c.arm == "steering_off")
        self.assertFalse(off_c.h1_cost_supported)

    def test_quality_loss_beyond_margin_fails_noninferiority(self) -> None:
        rows = []
        for t in range(10):
            for s in (0, 1, 2):
                rows.append(
                    _row(f"t{t}", s, "baham", success=0.0 if t < 4 else 1.0, tokens=100)
                )
                rows.append(_row(f"t{t}", s, "fixed_rag", success=1.0, tokens=500))
        with tempfile.TemporaryDirectory() as tmp:
            arm = _arm(Path(tmp), "only", rows)
            r = analyze({"only": arm}, replicates=300)
        c = r.contrasts[0]
        self.assertTrue(c.h1_cost_supported)
        self.assertFalse(c.h2_noninferior)  # 40% success loss > 0.10 margin


if __name__ == "__main__":
    unittest.main()
