"""SWE-bench (Lite) prediction adapter for the memory-architecture comparison.

This answers the "bespoke tasks only" critique by running the same coding-agent
loop, under each memory architecture, on a public benchmark. It deliberately
does *not* score anything itself: it writes predictions in the official
SWE-bench format (``instance_id``, ``model_name_or_path``, ``model_patch``) so
the official harness evaluates them, exactly as for any other system:

    python -m swebench.harness.run_evaluation \\
        --dataset_name princeton-nlp/SWE-bench_Lite \\
        --predictions_path <out>/predictions_<arch>.jsonl \\
        --max_workers 4 --run_id baham_<arch>

Per instance and architecture it clones the repository at ``base_commit`` into
a fresh workspace, runs the coding agent with write tools enabled on the
problem statement, and records ``git diff`` of the workspace as the patch.
Instance input is a local JSONL export of the dataset (one instance per line,
fields as published: ``instance_id``, ``repo``, ``base_commit``,
``problem_statement``). Runs are resumable: instances already present in an
architecture's predictions file are skipped.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..models import Architecture

DEFAULT_ARCHITECTURES: tuple[Architecture, ...] = (
    Architecture.FIXED_RAG,
    Architecture.HIAGENT,
    Architecture.AGENTIC_PLAN_CACHING,
    Architecture.BAHAM,
)

GOAL_TEMPLATE = """You are fixing a GitHub issue in the repository checked out in your workspace.

Issue ({instance_id}):
{problem_statement}

Instructions:
- Locate the code responsible for the issue (use grep, search_files, read_file, view_outline).
- Make the minimal source change that resolves the issue using edit_file or write_file.
- Do not modify or add test files; the evaluation applies its own tests.
- When the fix is in place, finish with a one-paragraph summary of what you changed and why.
"""


@dataclass
class SweInstance:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str


@dataclass
class InstanceRun:
    instance_id: str
    architecture: str
    patch_lines: int
    steps: int
    token_cost: int
    finished: bool
    error: str = ""


def load_instances(path: Path, limit: int | None = None) -> list[SweInstance]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        raw: list[dict[str, Any]] = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    instances = [
        SweInstance(
            instance_id=r["instance_id"],
            repo=r["repo"],
            base_commit=r["base_commit"],
            problem_statement=r["problem_statement"],
        )
        for r in raw
    ]
    return instances[:limit] if limit else instances


def build_goal(instance: SweInstance) -> str:
    return GOAL_TEMPLATE.format(
        instance_id=instance.instance_id,
        problem_statement=instance.problem_statement.strip(),
    )


def _git(args: Sequence[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def prepare_workspace(
    instance: SweInstance,
    workspace: Path,
    *,
    repo_source: Callable[[SweInstance], str] | None = None,
) -> Path:
    """Fresh checkout of ``instance.repo`` at ``base_commit`` in ``workspace``.

    ``repo_source`` maps an instance to a clone URL or local path; by default
    ``https://github.com/<repo>.git``. Tests and offline mirrors override it.
    """
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.parent.mkdir(parents=True, exist_ok=True)
    source = (
        repo_source(instance)
        if repo_source
        else f"https://github.com/{instance.repo}.git"
    )
    subprocess.run(
        ["git", "clone", "--quiet", source, str(workspace)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(["checkout", "--quiet", instance.base_commit], workspace)
    return workspace


def extract_patch(workspace: Path) -> str:
    """The agent's source change as a unified diff (untracked files included)."""
    _git(["add", "-A"], workspace)
    return _git(["diff", "--cached", "--no-color"], workspace)


def _done_ids(predictions: Path) -> set[str]:
    if not predictions.is_file():
        return set()
    return {
        json.loads(line)["instance_id"]
        for line in predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def run_predictions(
    instances: Sequence[SweInstance],
    out_dir: Path,
    *,
    architectures: Sequence[Architecture] = DEFAULT_ARCHITECTURES,
    model: str | None = None,
    max_steps: int = 60,
    workspace_root: Path | None = None,
    repo_source: Callable[[SweInstance], str] | None = None,
    agent_runner: Callable[..., Any] | None = None,
) -> list[InstanceRun]:
    """Run every architecture on every instance and write official predictions.

    ``agent_runner`` defaults to ``run_coding_agent``; tests inject a stub.
    """
    from ..agents.coding_agent import run_coding_agent
    from ..config import agent_model

    runner = agent_runner or run_coding_agent
    resolved_model = model or agent_model()
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_root = workspace_root or (out_dir / "workspaces")
    runs: list[InstanceRun] = []
    for arch in architectures:
        predictions = out_dir / f"predictions_{arch.value}.jsonl"
        done = _done_ids(predictions)
        for inst in instances:
            if inst.instance_id in done:
                continue
            ws = ws_root / arch.value / inst.instance_id
            patch = ""
            record = InstanceRun(inst.instance_id, arch.value, 0, 0, 0, False)
            try:
                prepare_workspace(inst, ws, repo_source=repo_source)
                result = runner(
                    build_goal(inst),
                    task_id=inst.instance_id,
                    workspace=ws,
                    allow_write=True,
                    architecture=arch,
                    model=resolved_model,
                    max_steps=max_steps,
                )
                patch = extract_patch(ws)
                record.steps = int(getattr(result, "steps", 0) or 0)
                record.token_cost = int(getattr(result, "token_cost", 0) or 0)
                record.finished = bool(getattr(result, "success", False))
            except Exception as exc:  # noqa: BLE001 - one instance must not sink the run
                record.error = f"{type(exc).__name__}: {exc}"[:500]
            record.patch_lines = patch.count("\n")
            with predictions.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "instance_id": inst.instance_id,
                            "model_name_or_path": f"baham-{arch.value}-{resolved_model}",
                            "model_patch": patch,
                        }
                    )
                    + "\n"
                )
            with (out_dir / "runs.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record)) + "\n")
            runs.append(record)
    (out_dir / "EVALUATE.md").write_text(
        _evaluate_instructions(architectures), encoding="utf-8"
    )
    return runs


def _evaluate_instructions(architectures: Sequence[Architecture]) -> str:
    lines = [
        "# Scoring these predictions with the official SWE-bench harness",
        "",
        "```bash",
        "pip install swebench   # requires Docker",
    ]
    for arch in architectures:
        lines.append(
            "python -m swebench.harness.run_evaluation "
            "--dataset_name princeton-nlp/SWE-bench_Lite "
            f"--predictions_path predictions_{arch.value}.jsonl "
            f"--max_workers 4 --run_id baham_{arch.value}"
        )
    lines += [
        "```",
        "",
        "Report % resolved per architecture with the per-instance token costs in",
        "`runs.jsonl`. Instances where a run errored still get an (empty) prediction",
        "so all architectures are scored on the same instance set.",
        "",
    ]
    return "\n".join(lines)
