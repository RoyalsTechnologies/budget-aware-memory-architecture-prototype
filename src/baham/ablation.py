"""Matched component knockouts on the delayed-recall store protocol.

RQ2 asks which BA-HAM pieces move cost and which move delayed recall. This
module runs the intact utility twin against four single-component removals on
the same tasks, budgets, and scoring as the held-out controller comparison.
The learned policy is not in the loop, so a tier knockout is not confounded
with fallback to the teacher.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agent import SimulatedAgent
from .budgets import get_budget
from .costing import tokenizer_id
from .experiment_protocol import evaluation_manifest, write_manifest
from .models import Architecture, BudgetRegime, Task
from .rl.eval import HELD_OUT_SEED_OFFSET
from .rl.tasks import iter_training_tasks, parse_horizons
from .rl.train import _score_episode


INTACT = Architecture.BAHAM_UTILITY
KNOCKOUTS: tuple[Architecture, ...] = (
    Architecture.BAHAM_NO_CONTROLLER,
    Architecture.BAHAM_NO_SEMANTIC,
    Architecture.BAHAM_NO_PLAN_CACHE,
    Architecture.BAHAM_NO_ARCHIVE,
)
ABLATION_ARCHITECTURES: tuple[Architecture, ...] = (INTACT, *KNOCKOUTS)


@dataclass
class KnockoutRow:
    architecture: str
    budget_regime: str
    task_id: str
    seed: int
    horizon: int
    success: float
    delayed_recall: float
    token_cost: int
    fact_index_present: bool
    plan_cache_items: int
    archive_items: int
    episodic_items: int
    final_tokens: int = 0


@dataclass
class KnockoutSummary:
    architecture: str
    n: int
    mean_success: float
    mean_delayed_recall: float
    mean_tokens: float
    delta_delayed_recall: float
    delta_tokens: float
    ci95_delayed_recall: float
    ci95_tokens: float
    fact_index_rate: float
    mean_plan_cache_items: float
    mean_archive_items: float
    mean_episodic_items: float


@dataclass
class AblationResult:
    out: str
    n_tasks: int
    horizons: list[int]
    regimes: list[str]
    seed: int
    held_out_seed_offset: int
    episodes_per_architecture: int
    summaries: list[KnockoutSummary] = field(default_factory=list)
    by_horizon: dict[str, list[KnockoutSummary]] = field(default_factory=dict)
    rows: list[KnockoutRow] = field(default_factory=list)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 6)


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return round(1.96 * statistics.stdev(values) / (len(values) ** 0.5), 6)


def _fact_index_present(agent: SimulatedAgent) -> bool:
    return any(
        item.metadata.get("kind") == "baham_fact_index"
        for item in agent.memory.semantic
    )


def run_knockout_episode(
    task: Task,
    architecture: Architecture,
    regime: BudgetRegime,
) -> KnockoutRow:
    """Run one store episode. Token accounting matches the RQ3 episode runner."""
    budget = get_budget(regime)
    agent = SimulatedAgent(
        architecture,
        regime,
        budget,
        prefer_rl=False,
        rl_horizon=len(task.steps),
    )

    def _retrieve(query: str, *, final: bool = False) -> list[Any]:
        items = agent.retrieve(query, final=final)
        agent.token_cost += sum(item.token_cost for item in items)
        return items

    for idx, step in enumerate(task.steps, 1):
        query = f"{task.description} {step.need}"
        _retrieve(query)
        agent.write(task, idx, step.observation(), step.need)

    final_items = _retrieve(task.query_for_final(), final=True)
    text = "\n".join(item.content for item in final_items)
    success, delayed, _shaped = _score_episode(task, text, agent.token_cost)
    return KnockoutRow(
        architecture=architecture.value,
        budget_regime=regime.value,
        task_id=task.id,
        seed=int(task.seed or 0),
        horizon=len(task.steps),
        success=success,
        delayed_recall=delayed,
        token_cost=agent.token_cost,
        fact_index_present=_fact_index_present(agent),
        plan_cache_items=len(agent.memory.plan_cache),
        archive_items=len(agent.memory.archive),
        episodic_items=len(agent.memory.episodic),
        final_tokens=sum(item.token_cost for item in final_items),
    )


def summarize_knockout(
    rows: list[KnockoutRow],
    architecture: str,
    *,
    reference: KnockoutSummary | None = None,
) -> KnockoutSummary:
    subset = [row for row in rows if row.architecture == architecture]
    recall = [row.delayed_recall for row in subset]
    tokens = [float(row.token_cost) for row in subset]
    mean_recall = _mean(recall)
    mean_tokens = _mean(tokens)
    return KnockoutSummary(
        architecture=architecture,
        n=len(subset),
        mean_success=_mean([row.success for row in subset]),
        mean_delayed_recall=mean_recall,
        mean_tokens=mean_tokens,
        delta_delayed_recall=round(
            mean_recall - (reference.mean_delayed_recall if reference else mean_recall),
            6,
        ),
        delta_tokens=round(
            mean_tokens - (reference.mean_tokens if reference else mean_tokens),
            6,
        ),
        ci95_delayed_recall=_ci95(recall),
        ci95_tokens=_ci95(tokens),
        fact_index_rate=_mean(
            [1.0 if row.fact_index_present else 0.0 for row in subset]
        ),
        mean_plan_cache_items=_mean([float(row.plan_cache_items) for row in subset]),
        mean_archive_items=_mean([float(row.archive_items) for row in subset]),
        mean_episodic_items=_mean([float(row.episodic_items) for row in subset]),
    )


def _summaries_for(rows: list[KnockoutRow]) -> list[KnockoutSummary]:
    intact = summarize_knockout(rows, INTACT.value)
    ordered = [intact]
    for architecture in KNOCKOUTS:
        ordered.append(summarize_knockout(rows, architecture.value, reference=intact))
    return ordered


def evaluate_ablations(
    *,
    out: Path,
    n_tasks: int = 12,
    horizons: tuple[int, ...] | str = (8, 16, 32),
    regimes: list[BudgetRegime] | None = None,
    seed: int = 0,
    held_out_offset: int = HELD_OUT_SEED_OFFSET,
) -> AblationResult:
    """Knock out one component at a time against ``baham_utility``."""
    horizon_tuple = (
        parse_horizons(horizons) if isinstance(horizons, str) else tuple(horizons)
    )
    eval_regimes = regimes or [
        BudgetRegime.STRICT,
        BudgetRegime.BALANCED,
        BudgetRegime.GENEROUS,
    ]
    tasks = iter_training_tasks(
        n_tasks, horizons=horizon_tuple, seed=seed + held_out_offset
    )
    rows: list[KnockoutRow] = []
    for regime in eval_regimes:
        for task in tasks:
            for architecture in ABLATION_ARCHITECTURES:
                rows.append(run_knockout_episode(task, architecture, regime))

    summaries = _summaries_for(rows)
    by_horizon: dict[str, list[KnockoutSummary]] = {}
    for horizon in horizon_tuple:
        horizon_rows = [row for row in rows if row.horizon == horizon]
        if horizon_rows:
            by_horizon[str(horizon)] = _summaries_for(horizon_rows)

    result = AblationResult(
        out=str(out),
        n_tasks=n_tasks,
        horizons=list(horizon_tuple),
        regimes=[regime.value for regime in eval_regimes],
        seed=seed,
        held_out_seed_offset=held_out_offset,
        episodes_per_architecture=n_tasks * len(eval_regimes),
        summaries=summaries,
        by_horizon=by_horizon,
        rows=rows,
    )
    _write_ablation_artifacts(out, result)
    return result


def _write_ablation_artifacts(out: Path, result: AblationResult) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "baham_rq2_knockout_eval_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "reference": INTACT.value,
        "knockouts": [architecture.value for architecture in KNOCKOUTS],
        "n_tasks": result.n_tasks,
        "horizons": result.horizons,
        "regimes": result.regimes,
        "seed": result.seed,
        "held_out_seed_offset": result.held_out_seed_offset,
        "episodes_per_architecture": result.episodes_per_architecture,
        "scoring": "delayed_recall_store_protocol",
        "tokenizer": tokenizer_id(),
        "summaries": [asdict(item) for item in result.summaries],
        "by_horizon": {
            horizon: [asdict(item) for item in items]
            for horizon, items in result.by_horizon.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fieldnames = list(KnockoutRow.__dataclass_fields__.keys())
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.rows:
            writer.writerow(asdict(row))
    write_manifest(
        out / "manifest.json",
        evaluation_manifest(
            kind="baham_rq2_knockout_eval",
            model="store_simulator",
            temperature=0.0,
            seeds=[
                result.seed + result.held_out_seed_offset + i
                for i in range(result.n_tasks)
            ],
            extra={
                "reference": INTACT.value,
                "knockouts": [architecture.value for architecture in KNOCKOUTS],
                "held_out_seed_offset": result.held_out_seed_offset,
                "horizons": result.horizons,
                "budget_regimes": result.regimes,
                "episodes_per_architecture": result.episodes_per_architecture,
                "claim_level": "matched_store_knockout",
            },
        ),
    )


def format_knockout_table(summaries: list[KnockoutSummary]) -> str:
    """Plain-text knockout table: delayed recall and tokens versus the intact twin."""
    header = (
        f"{'architecture':<24} {'recall':>8} {'tokens':>8} "
        f"{'d_recall':>10} {'d_tokens':>10}"
    )
    lines = [header]
    for item in summaries:
        lines.append(
            f"{item.architecture:<24} {item.mean_delayed_recall:8.4f} "
            f"{item.mean_tokens:8.1f} {item.delta_delayed_recall:10.4f} "
            f"{item.delta_tokens:10.1f}"
        )
    return "\n".join(lines)
