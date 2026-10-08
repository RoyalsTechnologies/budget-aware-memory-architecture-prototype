from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import PROJECT_ROOT, agent_model
from ..models import Architecture, BudgetRegime
from .base import AgentRunResult, RealMemoryAgent
from .build_workspace import prepare_build_workspace
from .coding import CodingTask, coding_tools, default_coding_goals, load_coding_tasks
from .coding_prompt import CODING_SYSTEM_PROMPT


@dataclass
class CodingAgentResult(AgentRunResult):
    task_id: str = ""
    score: float = 0.0
    checks_passed: int = 0
    checks_total: int = 0
    tests_passed: bool | None = None
    files_changed: list[str] = field(default_factory=list)


def _score_answer(answer: str, checks: list[str]) -> tuple[float, int, int]:
    if not checks:
        return (1.0 if answer.strip() else 0.0, 0, 0)
    low = answer.lower()
    passed = sum(1 for c in checks if c.lower() in low)
    total = len(checks)
    return (passed / total, passed, total)


def _run_tests(workspace: Path) -> bool:
    try:
        proc = subprocess.run(
            ["python3", "-m", "unittest", "discover", "-s", "tests", "-q"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def _git_changed_files(workspace: Path) -> list[str]:
    try:
        proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return []
    if proc.returncode != 0:
        return []
    files = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if len(line) >= 4:
            files.append(line[3:].strip())
    return files


def _explicitly_finished(result: AgentRunResult) -> bool:
    """True only when the coding agent emitted an explicit finish action."""
    return any(log.action == "finish" for log in result.logs)


class CodingAgent(RealMemoryAgent):
    """Repository coding agent with exploration, edit, test, and scored completion."""

    def _required_tool_blocker(self, logs) -> str | None:
        base_blocker = super()._required_tool_blocker(logs)
        if base_blocker:
            return base_blocker
        # Avoid unbounded blocked_finish recursion if a small/local model ignores
        # the corrective message. After two nudges, allow finish; run_coding()
        # will still mark the run failed when tests/checks were not satisfied.
        if sum(1 for log in logs if log.action == "blocked_finish") >= 2:
            return None
        if self.allow_write and not any(
            log.action in {"write_file", "edit_file"} for log in logs
        ):
            return (
                "Coding task is not complete: write or edit the required application "
                "and test files before finishing."
            )
        if self.verify_tests and not any(
            log.action in {"run_command", "run_tests"} for log in logs
        ):
            return (
                "Coding task is not complete: run the relevant test command before "
                "finishing, and include the test result in final_answer."
            )
        return None

    def __init__(
        self,
        goal: str,
        workspace: Path,
        *,
        task_id: str = "",
        success_checks: list[str] | None = None,
        verify_tests: bool = False,
        allow_write: bool = False,
        architecture: Architecture | str = Architecture.BAHAM,
        budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
        model: str | None = None,
        max_steps: int = 80,
        orchestrator: str = "langgraph",
    ):
        super().__init__(
            goal,
            coding_tools(workspace, allow_write=allow_write),
            architecture=architecture,
            budget_regime=budget_regime,
            model=model or agent_model(),
            max_steps=max_steps,
            workspace=workspace,
            system_prompt=CODING_SYSTEM_PROMPT,
        )
        self.task_id = task_id
        self.success_checks = success_checks or []
        self.verify_tests = verify_tests
        self.allow_write = allow_write
        self._workspace = workspace
        self.orchestrator = orchestrator

    def run_coding(self) -> CodingAgentResult:
        base = super().run("coding", orchestrator=self.orchestrator)
        score, passed, total = _score_answer(base.final_answer, self.success_checks)
        tests_passed: bool | None = None
        if self.verify_tests and base.final_answer:
            tests_passed = _run_tests(self._workspace)
        files_changed = _git_changed_files(self._workspace) if self.allow_write else []

        # The generic real-agent loop treats step-budget exhaustion after useful
        # tool work as success so forex/tool-loop demos are not marked failed
        # solely because a small model omitted ``finish``. For coding tasks,
        # that fallback is too permissive: a partially edited workspace should
        # not count as a completed build unless the agent explicitly finishes,
        # then passes the requested answer checks and tests below.
        success = base.success and _explicitly_finished(base)
        if self.success_checks:
            success = success and passed == total
        if self.verify_tests:
            success = success and bool(tests_passed)

        return CodingAgentResult(
            agent_type=base.agent_type,
            goal=base.goal,
            architecture=base.architecture,
            budget_regime=base.budget_regime,
            success=success,
            final_answer=base.final_answer,
            steps=base.steps,
            token_cost=base.token_cost,
            run_id=base.run_id,
            logs=base.logs,
            task_id=self.task_id,
            score=round(score, 4),
            checks_passed=passed,
            checks_total=total,
            tests_passed=tests_passed,
            files_changed=files_changed,
        )


def run_coding_agent(
    goal: str,
    *,
    task_id: str = "",
    success_checks: list[str] | None = None,
    verify_tests: bool = False,
    allow_write: bool = False,
    workspace: Path | None = None,
    architecture: Architecture | str = Architecture.BAHAM,
    budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
    model: str | None = None,
    max_steps: int = 80,
    orchestrator: str = "langgraph",
    out_dir: Path | None = None,
) -> CodingAgentResult:
    ws = (workspace or PROJECT_ROOT).resolve()
    agent = CodingAgent(
        goal,
        ws,
        task_id=task_id,
        success_checks=success_checks,
        verify_tests=verify_tests,
        allow_write=allow_write,
        architecture=architecture,
        budget_regime=budget_regime,
        model=model,
        max_steps=max_steps,
        orchestrator=orchestrator,
    )
    result = agent.run_coding()
    if out_dir:
        _write_run_log(result, out_dir)
    return result


def run_coding_task(task: CodingTask, **kwargs: object) -> CodingAgentResult:
    return run_coding_agent(
        task.goal,
        task_id=task.task_id,
        success_checks=task.success_checks,
        verify_tests=task.verify_tests,
        allow_write=task.allow_write,
        max_steps=task.max_steps,
        **kwargs,  # type: ignore[arg-type]
    )


def run_coding_tasks_file(
    tasks_path: Path,
    out_dir: Path,
    *,
    limit: int | None = None,
    architecture: Architecture | str = Architecture.BAHAM,
    model: str | None = None,
) -> list[CodingAgentResult]:
    tasks = load_coding_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_root = (out_dir / "workspaces").resolve()
    results: list[CodingAgentResult] = []
    for task in tasks:
        # Build tasks write files; always run them in an isolated workspace so
        # the agent never mutates the project repository.
        workspace = prepare_build_workspace(task, ws_root)
        results.append(
            run_coding_task(
                task,
                workspace=workspace,
                out_dir=out_dir,
                architecture=architecture,
                model=model,
            )
        )
    summary = [
        {
            "task_id": r.task_id,
            "goal": r.goal,
            "success": r.success,
            "score": r.score,
            "steps": r.steps,
            "token_cost": r.token_cost,
            "tests_passed": r.tests_passed,
        }
        for r in results
    ]
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return results


def run_coding_benchmark(
    *,
    goals: list[str] | None = None,
    out_dir: Path,
    architecture: Architecture | str = Architecture.BAHAM,
    max_steps: int = 80,
    model: str | None = None,
) -> list[CodingAgentResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_root = (out_dir / "workspaces").resolve()
    results: list[CodingAgentResult] = []
    for i, goal in enumerate(goals or default_coding_goals(), 1):
        task_id = f"bench_{i:03d}"
        # Default benchmark goals are build tasks; run each in an isolated,
        # writable workspace instead of mutating the project repository.
        bench_task = CodingTask(
            task_id=task_id, goal=goal, success_checks=[], allow_write=True
        )
        workspace = prepare_build_workspace(bench_task, ws_root)
        results.append(
            run_coding_agent(
                goal,
                task_id=task_id,
                allow_write=True,
                workspace=workspace,
                max_steps=max_steps,
                architecture=architecture,
                model=model,
                out_dir=out_dir,
            )
        )
    summary = [
        {
            "task_id": r.task_id,
            "goal": r.goal,
            "success": r.success,
            "token_cost": r.token_cost,
        }
        for r in results
    ]
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return results


def _write_run_log(result: CodingAgentResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = (result.task_id or result.goal[:40]).replace(" ", "_").replace("/", "-")
    payload = {
        "task_id": result.task_id,
        "goal": result.goal,
        "architecture": result.architecture,
        "budget_regime": result.budget_regime,
        "success": result.success,
        "score": result.score,
        "checks_passed": result.checks_passed,
        "checks_total": result.checks_total,
        "tests_passed": result.tests_passed,
        "files_changed": result.files_changed,
        "final_answer": result.final_answer,
        "steps": result.steps,
        "token_cost": result.token_cost,
        "created_at": datetime.now(UTC).isoformat(),
        "logs": [log.__dict__ for log in result.logs],
    }
    (out_dir / f"coding_{slug}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    jsonl = out_dir / f"coding_{slug}.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for log in result.logs:
            f.write(json.dumps(log.__dict__) + "\n")
