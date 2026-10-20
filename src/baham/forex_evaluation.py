from __future__ import annotations

import csv
import hashlib
import json
import os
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
from .llm import request_options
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
    resume: bool = False,
) -> list[CodingEvalRow]:
    """Run multi-phase forex tasks across memory architectures.

    ``seeds`` and ``enforce_horizon`` default to the experiment-wide ``.env``
    constants (``BAHAM_SEEDS``, ``BAHAM_ENFORCE_HORIZON``) when not passed, so
    every architecture is evaluated under the same repeat count and horizon
    policy. ``enforce_horizon`` refuses an early finish until each task's
    ``memory_required_at`` step, so the designed delayed-recall delay actually
    elapses with genuine intervening monitoring context.

    A task that raises (for example an upstream API failure that outlasts the
    retries) is recorded as an ``error`` row and the run continues. With
    ``resume`` an interrupted run reloads ``summary.json`` and skips completed
    (seed, task, regime, architecture) cells, retrying errored ones.
    """
    from .config import (
        agent_temperature,
        baham_context_window,
        baham_memory_pack,
        baham_task_card,
        harness_steering,
        perturbation_condition,
        rule_gate,
        strict_comparison,
    )
    from .config import enforce_horizon as cfg_enforce_horizon
    from .config import experiment_seeds

    tasks = load_forex_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"No forex tasks found in {tasks_path}")

    archs = list(architectures or BENCHMARK_ARCHITECTURES)
    if any(a.is_paper_baseline for a in archs) and not strict_comparison():
        # Paper-faithful baselines always run strict; comparing them with
        # architectures that still get salvage, steering and nudges would be
        # a mixed comparison. Require the experiment-wide strict mode.
        mixed = [a.value for a in archs if not a.is_paper_baseline]
        if mixed:
            raise ValueError(
                "Paper-faithful baselines run in strict comparison mode; set "
                "BAHAM_STRICT_COMPARISON=true so "
                f"{', '.join(mixed)} run under the same conditions."
            )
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
                # Full experimental condition, so a pre-registered protocol card
                # can be checked against what actually ran.
                "agent_temperature": agent_temperature(),
                # Effective settings: strict comparison switches steering and
                # the rule gate off, and paper-faithful baselines always run
                # strict (RealMemoryAgent.__init__).
                "rule_gate": rule_gate() and not strict_comparison(),
                "strict_comparison": strict_comparison(),
                "paper_baselines_strict": True,
                "baham_context_window": baham_context_window(),
                "baham_task_card": baham_task_card(),
                "baham_memory_pack": baham_memory_pack(),
                "perturbation": perturbation_condition(),
                "apc_small_model": os.getenv("BAHAM_APC_SMALL_MODEL", "")
                or "llama3.2:1b",
                "llm_request_options": request_options(),
                "rl_checkpoint": _rl_checkpoint_record(),
                "strict_architectures": [
                    a.value for a in archs if strict_comparison() or a.is_paper_baseline
                ],
                "harness_steering": harness_steering(),
                "resumed": resume,
                "task_count": len(tasks),
                "token_cost_split": (
                    "mean_tokens_per_step plus tokens_at_shared_horizon "
                    "and tail_tokens when per-step traces exist"
                ),
            },
        ),
    )

    done: set[tuple[int, str, str, str]] = set()
    if not resume:
        # A fresh run starts with an empty APC plan cache: test-time memory
        # must not leak from an earlier run into this one.
        import shutil

        shutil.rmtree(out_dir / "apc_cache", ignore_errors=True)
    if resume:
        rows = _load_existing_rows(out_dir)
        done = {(r.seed, r.task_id, r.budget_regime, r.architecture) for r in rows}

    for seed in seed_list:
        for task in tasks:
            run_task = _task_with_step_cap(task, max_steps)
            horizon_floor = (
                int(run_task.memory_required_at or 0) if enforce_horizon else 0
            )
            for regime in regimes:
                for arch in archs:
                    if (seed, run_task.task_id, regime.value, arch.value) in done:
                        continue
                    try:
                        result = run_forex_task(
                            run_task,
                            architecture=arch,
                            budget_regime=regime,
                            model=resolved_model,
                            horizon_floor=horizon_floor,
                            baseline_options=_baseline_options(
                                arch, out_dir, seed=seed, regime=regime
                            ),
                            perturbation_seed=seed,
                            out_dir=(
                                out_dir
                                / "runs"
                                / f"seed{seed}"
                                / arch.value
                                / regime.value
                                / run_task.task_id
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001 - one task must not sink the run
                        rows.append(
                            _failed_row(
                                run_task,
                                architecture=arch.value,
                                budget_regime=regime.value,
                                seed=seed,
                                error=f"{type(exc).__name__}: {exc}"[:500],
                            )
                        )
                        _write_outputs(out_dir, rows)
                        continue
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


def _rl_checkpoint_record() -> dict[str, object]:
    """Path and SHA-256 of the learned BA-HAM controller the run would load."""
    from .rl.controller import default_checkpoint_path, rl_disabled

    path = default_checkpoint_path()
    if rl_disabled() or not path.is_file():
        return {"path": str(path), "sha256": None, "loaded": False}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": digest, "loaded": True}


def _baseline_options(
    arch: Architecture, out_dir: Path, *, seed: int, regime: BudgetRegime
) -> dict[str, object]:
    """Per-run options for paper-faithful baselines.

    APC's plan cache is test-time memory reused across tasks (Zhang et al.,
    Alg. 1), so it persists across the task stream within one arm, seed and
    regime, and never leaks between arms or seeds.
    """
    if arch is Architecture.APC_PAPER:
        options: dict[str, object] = {
            "cache_path": out_dir / "apc_cache" / f"seed{seed}_{regime.value}.json"
        }
        small = os.getenv("BAHAM_APC_SMALL_MODEL", "").strip()
        if small:
            # The small LM for keyword extraction, adaptation and filtering
            # (Zhang et al. use Llama-3.1-8B as the small planner).
            options["small_model"] = small
        return options
    return {}


def _failed_row(
    task: ForexTask, *, architecture: str, budget_regime: str, seed: int, error: str
) -> CodingEvalRow:
    """A row for a task that aborted, marked so analysis can exclude it.

    Scoring an infrastructure failure (e.g. an exhausted 503) as a quality
    failure would bias the comparison toward whichever architecture happened to
    hit a healthy endpoint; the pre-registered analysis excludes such cells
    pairwise instead.
    """
    return CodingEvalRow(
        task_id=task.task_id,
        architecture=architecture,
        budget_regime=budget_regime,
        stress="clean",
        seed=seed,
        variant_id="error",
        horizon_steps=0,
        delayed_recall_gap=0,
        delayed_recall_success=0.0,
        success=0.0,
        token_cost=0,
        retrieval_calls=0,
        latency_ms=0.0,
        retrieval_precision=0.0,
        useful_memory_ratio=0.0,
        redundant_context_ratio=0.0,
        plan_consistency=0.0,
        robustness=0.0,
        cost_normalized_success=0.0,
        score=0.0,
        checks_passed=0,
        checks_total=len(task.success_checks or []),
        tests_passed=None,
        horizon_utilization=0.0,
        delayed_recall_measured=0,
        error=error,
    )


def _load_existing_rows(out_dir: Path) -> list[CodingEvalRow]:
    """Reload a partial run so ``resume`` skips cells that already completed.

    Errored rows are dropped so a resumed run retries them.
    """
    path = out_dir / "summary.json"
    if not path.is_file():
        return []
    known = set(CodingEvalRow.__dataclass_fields__)
    rows: list[CodingEvalRow] = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        if item.get("error"):
            continue
        rows.append(CodingEvalRow(**{k: v for k, v in item.items() if k in known}))
    return rows
