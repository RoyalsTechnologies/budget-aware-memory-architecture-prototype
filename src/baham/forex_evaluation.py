from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from .agents.forex import (
    FOREX_PROMPT_TEMPLATE,
    ForexTask,
    forex_system_prompt,
    load_forex_tasks,
    run_forex_task,
)
from .coding_evaluation import (
    BENCHMARK_ARCHITECTURES,
    CodingEvalRow,
    result_to_eval_row,
)
from .costing import annotate_token_step_split
from .config import agent_model
from .experiment_protocol import evaluation_manifest, write_manifest
from .models import Architecture, BudgetRegime

DEFAULT_FOREX_TASKS = Path("data/tasks/long_horizon_forex.jsonl")
DEFAULT_DEFENSE_TASKS = Path("data/tasks/defense_forex.jsonl")


def _write_outputs(out_dir: Path, rows: list[CodingEvalRow]) -> None:
    payload = [asdict(row) for row in rows]
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    if not payload:
        return
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def _task_with_step_cap(task: ForexTask, max_steps: int | None) -> ForexTask:
    if max_steps is None or max_steps <= 0:
        return task
    return replace(task, max_steps=max_steps)


def run_forex_evaluation(
    tasks_path: Path,
    out_dir: Path,
    *,
    architectures: list[Architecture] | None = None,
    budget_regimes: list[BudgetRegime] | None = None,
    model: str | None = None,
    limit: int | None = None,
    seeds: list[int] | None = None,
    max_steps: int | None = None,
    enforce_horizon: bool | None = None,
) -> list[CodingEvalRow]:
    """Run multi-phase forex tasks across memory architectures.

    ``seeds`` and ``enforce_horizon`` default to the experiment-wide ``.env``
    constants (``BAHAM_SEEDS``, ``BAHAM_ENFORCE_HORIZON``) when not passed, so
    every architecture is evaluated under the same repeat count and horizon
    policy. ``enforce_horizon`` refuses an early finish until each task's
    ``memory_required_at`` step, so the designed delayed-recall delay actually
    elapses with genuine intervening monitoring context.
    """
    from .config import enforce_horizon as cfg_enforce_horizon
    from .config import experiment_seeds

    tasks = load_forex_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"No forex tasks found in {tasks_path}")

    archs = list(architectures or BENCHMARK_ARCHITECTURES)
    regimes = list(budget_regimes or list(BudgetRegime))
    seed_list = list(seeds) if seeds else experiment_seeds()
    if enforce_horizon is None:
        enforce_horizon = cfg_enforce_horizon()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[CodingEvalRow] = []
    resolved_model = model or agent_model()
    write_manifest(
        out_dir / "manifest.json",
        evaluation_manifest(
            kind="long_horizon_forex_eval",
            model=resolved_model,
            seeds=seed_list,
            prompt_template=FOREX_PROMPT_TEMPLATE,
            prompt_text=forex_system_prompt(
                max_units=1000, allow_orders=False, long_horizon=True
            ),
            extra={
                "tasks_file": str(tasks_path),
                "environment_agent": "Forex Portfolio Manager",
                "architecture_role": "memory_controller_backend",
                "architectures": [a.value for a in archs],
                "budget_regimes": [r.value for r in regimes],
                "max_steps_override": max_steps,
                "enforce_horizon": enforce_horizon,
                "task_count": len(tasks),
                "token_cost_split": (
                    "mean_tokens_per_step plus tokens_at_shared_horizon "
                    "and tail_tokens when per-step traces exist"
                ),
            },
        ),
    )

    for seed in seed_list:
        for task in tasks:
            run_task = _task_with_step_cap(task, max_steps)
            horizon_floor = (
                int(run_task.memory_required_at or 0) if enforce_horizon else 0
            )
            for regime in regimes:
                for arch in archs:
                    result = run_forex_task(
                        run_task,
                        architecture=arch,
                        budget_regime=regime,
                        model=resolved_model,
                        horizon_floor=horizon_floor,
                        out_dir=(
                            out_dir
                            / "runs"
                            / f"seed{seed}"
                            / arch.value
                            / regime.value
                            / run_task.task_id
                        ),
                    )
                    delayed_recall = (
                        result.delayed_recall_success if run_task.early_checks else None
                    )
                    rows.append(
                        result_to_eval_row(
                            result,
                            task_id=run_task.task_id,
                            architecture=arch.value,
                            budget_regime=regime.value,
                            max_steps=run_task.max_steps,
                            delayed_recall_success=delayed_recall,
                            seed=seed,
                        )
                    )
                    rows = annotate_token_step_split(rows)
                    _write_outputs(out_dir, rows)

    return rows
