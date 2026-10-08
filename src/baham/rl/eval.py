"""Held-out comparison of the learned policy against the utility teacher.

RQ3 asks whether ``baham`` (linear-softmax policy with utility fallback) can
operate over the same action space as ``baham_utility``. This module runs both
controllers on the same delayed-recall store protocol, with held-out task seeds
disjoint from training.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..agent import SimulatedAgent
from ..budgets import get_budget
from ..experiment_protocol import evaluation_manifest, write_manifest
from ..models import Architecture, BudgetRegime, Task
from .controller import BahamRlController, default_checkpoint_path
from .policy import LinearSoftmaxPolicy
from .tasks import iter_training_tasks, parse_horizons
from .train import _score_episode


HELD_OUT_SEED_OFFSET = 10_000


@dataclass
class EpisodeRow:
    architecture: str
    budget_regime: str
    task_id: str
    seed: int
    horizon: int
    success: float
    delayed_recall: float
    token_cost: int
    shaped_return: float
    retrieve_steps: int
    fallback_steps: int
    fallback_rate: float
    final_used_fallback: bool
    mid_fallback_rate: float
    fact_index_present: bool
    archive_overflow: bool


@dataclass
class ControllerSummary:
    architecture: str
    n: int
    mean_success: float
    mean_delayed_recall: float
    mean_tokens: float
    mean_cns: float
    mean_fallback_rate: float
    final_fallback_rate: float
    mid_fallback_rate: float
    fact_index_rate: float
    archive_overflow_rate: float


@dataclass
class EvalResult:
    out: str
    checkpoint: str | None
    held_out_seed_offset: int
    n_tasks: int
    horizons: list[int]
    regimes: list[str]
    summaries: list[ControllerSummary] = field(default_factory=list)
    rows: list[EpisodeRow] = field(default_factory=list)


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 6)


def _fact_index_present(agent: SimulatedAgent) -> bool:
    return any(
        item.metadata.get("kind") == "baham_fact_index"
        for item in agent.memory.semantic
    )


def run_controller_episode(
    task: Task,
    architecture: Architecture,
    regime: BudgetRegime,
    controller: BahamRlController | None,
) -> EpisodeRow:
    """Run one delayed-recall episode on the store protocol."""
    budget = get_budget(regime)
    prefer_rl = architecture.uses_rl_controller
    agent = SimulatedAgent(
        architecture,
        regime,
        budget,
        rl_controller=controller if prefer_rl else None,
        prefer_rl=prefer_rl,
        rl_horizon=len(task.steps),
    )
    fallback_steps = 0
    retrieve_steps = 0

    def _retrieve(query: str) -> list[Any]:
        nonlocal fallback_steps, retrieve_steps
        items = agent.retrieve(query)
        retrieve_steps += 1
        agent.token_cost += sum(item.token_cost for item in items)
        if agent._rl is not None and agent._rl.used_fallback:
            fallback_steps += 1
        return items

    for idx, step in enumerate(task.steps, 1):
        query = f"{task.description} {step.need}"
        _retrieve(query)
        agent.write(task, idx, step.observation(), step.need)

    final_items = _retrieve(task.query_for_final())
    final_used_fallback = bool(agent._rl is not None and agent._rl.used_fallback)
    mid_fallbacks = max(0, fallback_steps - (1 if final_used_fallback else 0))
    mid_steps = max(1, retrieve_steps - 1)
    text = "\n".join(item.content for item in final_items)
    success, delayed, shaped = _score_episode(task, text, agent.token_cost)
    overflow = len(agent.memory.episodic) > budget.max_archive_items
    return EpisodeRow(
        architecture=architecture.value,
        budget_regime=regime.value,
        task_id=task.id,
        seed=int(task.seed or 0),
        horizon=len(task.steps),
        success=success,
        delayed_recall=delayed,
        token_cost=agent.token_cost,
        shaped_return=round(shaped, 6),
        retrieve_steps=retrieve_steps,
        fallback_steps=fallback_steps,
        fallback_rate=round(fallback_steps / max(1, retrieve_steps), 6),
        final_used_fallback=final_used_fallback,
        mid_fallback_rate=round(mid_fallbacks / mid_steps, 6),
        fact_index_present=_fact_index_present(agent),
        archive_overflow=overflow,
    )


def summarize(rows: list[EpisodeRow], architecture: str) -> ControllerSummary:
    subset = [row for row in rows if row.architecture == architecture]
    tokens = [float(row.token_cost) for row in subset]
    cns = [row.success / max(1.0, float(row.token_cost)) for row in subset]
    return ControllerSummary(
        architecture=architecture,
        n=len(subset),
        mean_success=_mean([row.success for row in subset]),
        mean_delayed_recall=_mean([row.delayed_recall for row in subset]),
        mean_tokens=_mean(tokens),
        mean_cns=_mean(cns),
        mean_fallback_rate=_mean([row.fallback_rate for row in subset]),
        final_fallback_rate=_mean(
            [1.0 if row.final_used_fallback else 0.0 for row in subset]
        ),
        mid_fallback_rate=_mean([row.mid_fallback_rate for row in subset]),
        fact_index_rate=_mean(
            [1.0 if row.fact_index_present else 0.0 for row in subset]
        ),
        archive_overflow_rate=_mean(
            [1.0 if row.archive_overflow else 0.0 for row in subset]
        ),
    )


def evaluate_controllers(
    *,
    out: Path,
    checkpoint: Path | None = None,
    n_tasks: int = 12,
    horizons: tuple[int, ...] | str = (8, 16, 32),
    regimes: list[BudgetRegime] | None = None,
    train_seed: int = 0,
    held_out_offset: int = HELD_OUT_SEED_OFFSET,
) -> EvalResult:
    """Compare ``baham`` and ``baham_utility`` on held-out delayed-recall tasks."""
    horizon_tuple = (
        parse_horizons(horizons) if isinstance(horizons, str) else tuple(horizons)
    )
    eval_regimes = regimes or [
        BudgetRegime.STRICT,
        BudgetRegime.BALANCED,
        BudgetRegime.GENEROUS,
    ]
    tasks = iter_training_tasks(
        n_tasks, horizons=horizon_tuple, seed=train_seed + held_out_offset
    )
    ckpt = checkpoint or default_checkpoint_path()
    policy_path = ckpt if ckpt.is_file() else None
    if policy_path is not None:
        learned = BahamRlController(
            policy=LinearSoftmaxPolicy.load(policy_path),
            checkpoint=policy_path,
            greedy=True,
            fallback=True,
        )
    else:
        # Explicit empty controller: do not silently load an ambient checkpoint.
        learned = BahamRlController(policy=None, greedy=True, fallback=True)

    rows: list[EpisodeRow] = []
    for regime in eval_regimes:
        for task in tasks:
            rows.append(
                run_controller_episode(
                    task, Architecture.BAHAM_UTILITY, regime, controller=None
                )
            )
            rows.append(
                run_controller_episode(
                    task, Architecture.BAHAM, regime, controller=learned
                )
            )

    summaries = [
        summarize(rows, Architecture.BAHAM.value),
        summarize(rows, Architecture.BAHAM_UTILITY.value),
    ]
    result = EvalResult(
        out=str(out),
        checkpoint=str(policy_path) if policy_path else None,
        held_out_seed_offset=held_out_offset,
        n_tasks=n_tasks,
        horizons=list(horizon_tuple),
        regimes=[regime.value for regime in eval_regimes],
        summaries=summaries,
        rows=rows,
    )
    _write_eval_artifacts(out, result, train_seed=train_seed)
    return result


def _write_eval_artifacts(out: Path, result: EvalResult, *, train_seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "baham_rq3_heldout_eval_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "checkpoint": result.checkpoint,
        "held_out_seed_offset": result.held_out_seed_offset,
        "n_tasks": result.n_tasks,
        "horizons": result.horizons,
        "regimes": result.regimes,
        "train_seed": train_seed,
        "summaries": [asdict(item) for item in result.summaries],
        "comparison": _comparison_block(result.summaries),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fieldnames = list(EpisodeRow.__dataclass_fields__.keys())
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.rows:
            writer.writerow(asdict(row))
    write_manifest(
        out / "manifest.json",
        evaluation_manifest(
            kind="baham_rq3_heldout_eval",
            model="store_simulator",
            temperature=0.0,
            seeds=[
                train_seed + result.held_out_seed_offset + i
                for i in range(result.n_tasks)
            ],
            extra={
                "controller_comparison": ["baham", "baham_utility"],
                "held_out_seed_offset": result.held_out_seed_offset,
                "horizons": result.horizons,
                "budget_regimes": result.regimes,
                "checkpoint": result.checkpoint,
                "claim_level": "held_out_store_protocol",
            },
        ),
    )


def _comparison_block(summaries: list[ControllerSummary]) -> dict[str, Any]:
    by_name = {item.architecture: item for item in summaries}
    learned = by_name.get(Architecture.BAHAM.value)
    teacher = by_name.get(Architecture.BAHAM_UTILITY.value)
    if learned is None or teacher is None:
        return {}
    return {
        "success_delta": round(learned.mean_success - teacher.mean_success, 6),
        "delayed_recall_delta": round(
            learned.mean_delayed_recall - teacher.mean_delayed_recall, 6
        ),
        "token_delta": round(learned.mean_tokens - teacher.mean_tokens, 6),
        "learned_matches_or_beats_teacher_quality": (
            learned.mean_success + 1e-9 >= teacher.mean_success
            and learned.mean_delayed_recall + 1e-9 >= teacher.mean_delayed_recall
        ),
        "final_recall_used_learned_policy": learned.final_fallback_rate <= 1e-9,
        "hard_constraints_held": (
            learned.fact_index_rate >= 1.0 - 1e-9
            and learned.archive_overflow_rate <= 1e-9
            and teacher.fact_index_rate >= 1.0 - 1e-9
            and teacher.archive_overflow_rate <= 1e-9
        ),
    }


def mean_ci_halfwidth(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    stdev = statistics.stdev(values)
    return round(1.96 * stdev / (len(values) ** 0.5), 6)
