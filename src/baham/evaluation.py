from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .agent import SimulatedAgent
from .analysis import write_publication_analysis
from .architecture_sets import ABLATION_ARCHITECTURES, BASELINE_ARCHITECTURES
from .budgets import get_budget
from .models import Architecture, BudgetRegime, RunResult
from .tasks import all_tasks


def run_experiment(
    out_dir: Path,
    include_ablations: bool = False,
    include_long: bool = True,
    seeds: int = 1,
    architectures: list[Architecture] | None = None,
) -> list[RunResult]:
    if seeds < 1:
        raise ValueError(
            "seeds must be >= 1 so each run has at least one deterministic benchmark instance"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[RunResult] = []
    if architectures is None:
        architectures = BASELINE_ARCHITECTURES + (
            [a for a in ABLATION_ARCHITECTURES if a not in BASELINE_ARCHITECTURES]
            if include_ablations
            else []
        )
    for task in all_tasks(include_long=include_long, seeds=seeds):
        for regime in BudgetRegime:
            budget = get_budget(regime)
            for arch in architectures:
                result = SimulatedAgent(arch, regime, budget).run(task)
                results.append(result)
                log_path = out_dir / f"{task.id}_{regime.value}_{arch.value}.jsonl"
                with log_path.open("w", encoding="utf-8") as f:
                    for row in result.logs:
                        f.write(json.dumps(asdict(row)) + "\n")
    write_outputs(out_dir, results)
    write_publication_analysis(out_dir, results)
    return results


def write_outputs(out_dir: Path, results: list[RunResult]) -> None:
    if not results:
        raise ValueError("results must not be empty")
    rows = []
    for r in results:
        d = asdict(r)
        d.pop("logs")
        rows.append(d)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_by_architecture(results: list[RunResult]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[RunResult]] = {}
    for r in results:
        grouped.setdefault(r.architecture, []).append(r)
    agg = {}
    for arch, rs in grouped.items():
        agg[arch] = {
            "mean_horizon_steps": round(sum(r.horizon_steps for r in rs) / len(rs), 4),
            "mean_delayed_recall_gap": round(
                sum(r.delayed_recall_gap for r in rs) / len(rs), 4
            ),
            "mean_delayed_recall_success": round(
                sum(r.delayed_recall_success for r in rs) / len(rs), 4
            ),
            "mean_success": round(sum(r.success for r in rs) / len(rs), 4),
            "mean_cost": round(sum(r.token_cost for r in rs) / len(rs), 4),
            "mean_cost_normalized_success": round(
                sum(r.cost_normalized_success for r in rs) / len(rs), 8
            ),
            "mean_robustness": round(sum(r.robustness for r in rs) / len(rs), 4),
        }
    return agg
