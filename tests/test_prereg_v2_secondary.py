import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baham.prereg_v2_secondary import analyze_secondary, render_markdown

TOKENS = {
    "baham": 100,
    "budgeted_retrieval": 400,
    "hiagent_paper": 120,
    "apc_paper": 1000,
}


def _row(arch, task, seed, tokens, success=True, recall=True, error=""):
    return {
        "architecture": arch,
        "task_id": task,
        "seed": seed,
        "token_cost": tokens,
        "success": success,
        "delayed_recall_success": recall,
        "error": error,
    }


def _write(path: Path, rows) -> Path:
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    return path


class SecondaryAnalysisTest(unittest.TestCase):
    def _primary(self, root: Path, error_on=None) -> Path:
        rows = []
        for t in range(6):
            for s in range(3):
                for arch, tok in TOKENS.items():
                    err = "boom" if error_on == (arch, t, s) else ""
                    rows.append(
                        _row(
                            arch,
                            f"T{t}",
                            s,
                            tok + t,
                            recall=(arch != "apc_paper" or t % 2 == 0),
                            error=err,
                        )
                    )
        return _write(root / "primary", rows)

    def test_relative_saving_and_substantial_threshold(self) -> None:
        with TemporaryDirectory() as tmp:
            rep = analyze_secondary(self._primary(Path(tmp)), replicates=200)
            by = {s.baseline: s for s in rep.savings}
            self.assertAlmostEqual(
                by["budgeted_retrieval"].relative_saving.mean,
                1 - 102.5 / 402.5,
                places=6,
            )
            self.assertTrue(by["budgeted_retrieval"].substantial)
            self.assertTrue(by["apc_paper"].substantial)
            # ~16% saving against HiAgent is real but not "substantial"
            self.assertFalse(by["hiagent_paper"].substantial)
            self.assertAlmostEqual(rep.level, 1 - 0.05 / 6, places=6)

    def test_recall_contrast_and_listwise_exclusion(self) -> None:
        with TemporaryDirectory() as tmp:
            rep = analyze_secondary(
                self._primary(Path(tmp), error_on=("hiagent_paper", 0, 0)),
                replicates=200,
            )
            self.assertEqual(rep.instances_used, 17)
            rec = {r.baseline: r for r in rep.recall}
            self.assertGreater(rec["apc_paper"].d_recall.mean, 0)
            self.assertTrue(rec["budgeted_retrieval"].noninferior)

    def test_window_ablation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = self._primary(root)
            abl = _write(
                root / "ablation",
                [
                    _row(
                        "baham",
                        f"T{t}",
                        s,
                        300 + t,
                        error="x" if (t, s) == (1, 1) else "",
                    )
                    for t in range(6)
                    for s in range(3)
                ],
            )
            rep = analyze_secondary(primary, abl, replicates=200)
            self.assertEqual(rep.instances_used_ablation, 17)
            self.assertIsNotNone(rep.ablation)
            assert rep.ablation is not None
            self.assertAlmostEqual(rep.ablation.d_tokens.mean, 200.0, places=6)
            self.assertEqual(rep.ablation.d_success.mean, 0.0)
            md = render_markdown(rep)
            self.assertIn("Window ablation", md)
            self.assertIn("Budgeted Retrieval", md)


if __name__ == "__main__":
    unittest.main()
