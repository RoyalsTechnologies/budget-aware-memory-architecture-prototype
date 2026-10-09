"""SWE-bench adapter writes official-format predictions with valid patches."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from baham.benchmarks.swebench import (
    SweInstance,
    build_goal,
    load_instances,
    run_predictions,
)
from baham.models import Architecture


def _git(args, cwd):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _make_repo(root: Path) -> tuple[Path, str]:
    repo = root / "upstream"
    repo.mkdir()
    _git(["init", "-q"], repo)
    _git(["config", "user.email", "t@example.com"], repo)
    _git(["config", "user.name", "t"], repo)
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    _git(["add", "."], repo)
    _git(["commit", "-qm", "buggy add"], repo)
    base = _git(["rev-parse", "HEAD"], repo).strip()
    # a later commit that must NOT leak into the checkout
    (repo / "later.txt").write_text("after base\n")
    _git(["add", "."], repo)
    _git(["commit", "-qm", "later"], repo)
    return repo, base


class SweBenchAdapterTest(unittest.TestCase):
    def test_predictions_format_patch_validity_isolation_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, base = _make_repo(root)
            inst = SweInstance(
                "demo__calc-1", "demo/calc", base, "add() subtracts instead of adding"
            )
            seen_workspaces: list[set[str]] = []

            def fixing_agent(goal, *, workspace, architecture, **_):
                self.assertIn("add() subtracts", goal)
                files = {p.name for p in workspace.iterdir() if p.name != ".git"}
                seen_workspaces.append(files)
                calc = workspace / "calc.py"
                # each architecture must start from the buggy base commit
                self.assertIn("a - b", calc.read_text())
                calc.write_text(calc.read_text().replace("a - b", "a + b"))
                return SimpleNamespace(steps=4, token_cost=1234, success=True)

            out = root / "out"
            archs = [Architecture.BAHAM, Architecture.FIXED_RAG]
            runs = run_predictions(
                [inst],
                out,
                architectures=archs,
                model="mock",
                repo_source=lambda i: str(repo),
                agent_runner=fixing_agent,
            )
            self.assertEqual(len(runs), 2)
            # checkout is at base_commit: the later commit's file is absent
            self.assertTrue(all("later.txt" not in ws for ws in seen_workspaces))

            for arch in archs:
                lines = (
                    (out / f"predictions_{arch.value}.jsonl").read_text().splitlines()
                )
                self.assertEqual(len(lines), 1)
                pred = json.loads(lines[0])
                self.assertEqual(
                    set(pred), {"instance_id", "model_name_or_path", "model_patch"}
                )
                self.assertEqual(pred["instance_id"], "demo__calc-1")
                self.assertIn("+    return a + b", pred["model_patch"])
                # the patch applies cleanly to a fresh checkout at base_commit
                check = root / f"apply_{arch.value}"
                _git(["clone", "-q", str(repo), str(check)], root)
                _git(["checkout", "-q", base], check)
                (check / "fix.patch").write_text(pred["model_patch"])
                _git(["apply", "--check", "fix.patch"], check)

            self.assertTrue((out / "EVALUATE.md").is_file())

            # resume: nothing re-runs
            calls: list[str] = []
            run_predictions(
                [inst],
                out,
                architectures=archs,
                model="mock",
                repo_source=lambda i: str(repo),
                agent_runner=lambda *a, **k: calls.append("ran"),
            )
            self.assertEqual(calls, [])

    def test_runner_error_yields_empty_prediction_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, base = _make_repo(root)
            insts = [
                SweInstance("x-1", "demo/calc", base, "boom"),
                SweInstance("x-2", "demo/calc", base, "fine"),
            ]

            def agent(goal, *, workspace, **_):
                if "boom" in goal:
                    raise RuntimeError("Model API HTTP 503")
                return SimpleNamespace(steps=1, token_cost=10, success=True)

            out = root / "out"
            runs = run_predictions(
                insts,
                out,
                architectures=[Architecture.BAHAM],
                model="mock",
                repo_source=lambda i: str(repo),
                agent_runner=agent,
            )
            self.assertEqual([r.instance_id for r in runs], ["x-1", "x-2"])
            self.assertIn("503", runs[0].error)
            preds = [
                json.loads(x)
                for x in (out / "predictions_baham.jsonl").read_text().splitlines()
            ]
            self.assertEqual(preds[0]["model_patch"], "")

    def test_load_instances_jsonl_and_json_array(self) -> None:
        row = {
            "instance_id": "a",
            "repo": "o/r",
            "base_commit": "c",
            "problem_statement": "p",
            "extra": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "i.jsonl"
            p1.write_text(
                json.dumps(row) + "\n" + json.dumps({**row, "instance_id": "b"}) + "\n"
            )
            p2 = Path(tmp) / "i.json"
            p2.write_text(json.dumps([row]))
            self.assertEqual([i.instance_id for i in load_instances(p1)], ["a", "b"])
            self.assertEqual(
                [i.instance_id for i in load_instances(p1, limit=1)], ["a"]
            )
            self.assertEqual(len(load_instances(p2)), 1)
        self.assertIn(
            "Do not modify or add test files",
            build_goal(SweInstance("a", "o/r", "c", "p")),
        )


if __name__ == "__main__":
    unittest.main()
