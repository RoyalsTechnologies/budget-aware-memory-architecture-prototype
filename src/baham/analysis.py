from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .models import RunResult

METRICS = [
    "success",
    "delayed_recall_success",
    "token_cost",
    "retrieval_precision",
    "useful_memory_ratio",
    "redundant_context_ratio",
    "plan_consistency",
    "robustness",
    "cost_normalized_success",
]

PAIRED_COMPARISON_METRICS = [
    "success",
    "delayed_recall_success",
    "token_cost",
    "retrieval_precision",
    "redundant_context_ratio",
    "robustness",
    "cost_normalized_success",
]


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return 1.96 * stdev(values) / math.sqrt(len(values))


def _cohens_dz(values: list[float]) -> float:
    """Within-pair standardized mean difference for paired comparisons."""
    if len(values) < 2:
        return 0.0
    sd = stdev(values)
    if sd == 0:
        return 0.0
    return mean(values) / sd


def _summarize(group: list[RunResult]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(group)}
    for metric in METRICS:
        values = [float(getattr(r, metric)) for r in group]
        out[f"mean_{metric}"] = round(mean(values), 8)
        out[f"ci95_{metric}"] = round(_ci95(values), 8)
    return out


def statistical_summary(results: list[RunResult]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[RunResult]] = defaultdict(list)
    for r in results:
        grouped[(r.architecture, r.budget_regime)].append(r)
    rows = []
    for (architecture, budget_regime), group in sorted(grouped.items()):
        rows.append(
            {
                "architecture": architecture,
                "budget_regime": budget_regime,
                **_summarize(group),
            }
        )
    return rows


def pareto_frontier(results: list[RunResult]) -> list[dict[str, Any]]:
    by_arch: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        by_arch[r.architecture].append(r)
    points = []
    for arch, group in by_arch.items():
        points.append(
            {
                "architecture": arch,
                "mean_success": round(mean(float(r.success) for r in group), 8),
                "mean_delayed_recall_success": round(
                    mean(float(r.delayed_recall_success) for r in group), 8
                ),
                "mean_cost": round(mean(float(r.token_cost) for r in group), 8),
                "mean_cost_normalized_success": round(
                    mean(float(r.cost_normalized_success) for r in group), 10
                ),
            }
        )
    frontier = []
    for p in points:
        dominated = any(
            q["mean_success"] >= p["mean_success"]
            and q["mean_cost"] <= p["mean_cost"]
            and (
                q["mean_success"] > p["mean_success"] or q["mean_cost"] < p["mean_cost"]
            )
            for q in points
            if q is not p
        )
        frontier.append({**p, "pareto_efficient": not dominated})
    return sorted(frontier, key=lambda r: (not r["pareto_efficient"], r["mean_cost"]))


def paired_effects(
    results: list[RunResult],
    focal_architectures: tuple[str, ...] = ("baham", "baham_hybrid"),
) -> list[dict[str, Any]]:
    """Compute paired deltas between focal architectures and comparators.

    Each comparison is matched by `(task_id, budget_regime)`, so differences are
    estimated within the same deterministic benchmark instance instead of from
    unrelated architecture means. This is more appropriate for thesis/paper
    reporting because task difficulty is controlled by construction.
    """

    by_cell: dict[tuple[str, str], dict[str, RunResult]] = defaultdict(dict)
    for r in results:
        by_cell[(r.task_id, r.budget_regime)][r.architecture] = r

    architectures = sorted({r.architecture for r in results})
    budget_regimes = sorted({r.budget_regime for r in results})
    rows: list[dict[str, Any]] = []
    for focal in focal_architectures:
        if focal not in architectures:
            continue
        for comparator in architectures:
            if comparator == focal:
                continue
            for budget_regime in budget_regimes:
                pairs = [
                    (cell[focal], cell[comparator])
                    for (_task_id, regime), cell in by_cell.items()
                    if regime == budget_regime and focal in cell and comparator in cell
                ]
                if not pairs:
                    continue
                row: dict[str, Any] = {
                    "focal_architecture": focal,
                    "comparator_architecture": comparator,
                    "budget_regime": budget_regime,
                    "n_pairs": len(pairs),
                }
                for metric in PAIRED_COMPARISON_METRICS:
                    deltas = [
                        float(getattr(a, metric)) - float(getattr(b, metric))
                        for a, b in pairs
                    ]
                    row[f"mean_delta_{metric}"] = round(mean(deltas), 8)
                    row[f"ci95_delta_{metric}"] = round(_ci95(deltas), 8)
                    row[f"cohens_dz_{metric}"] = round(_cohens_dz(deltas), 8)
                rows.append(row)
    return rows


def methods_manifest(results: list[RunResult]) -> dict[str, Any]:
    """Machine-readable run metadata for reproducibility reporting."""
    return {
        "artifact": "BA-HAM deterministic research prototype",
        "design": "fully crossed architecture × budget-regime evaluation over deterministic task variants",
        "unit_of_analysis": "one architecture run on one task variant under one budget regime",
        "pairing_key": ["task_id", "budget_regime"],
        "architectures": sorted({r.architecture for r in results}),
        "budget_regimes": sorted({r.budget_regime for r in results}),
        "n_runs": len(results),
        "n_unique_task_variants": len({r.task_id for r in results}),
        "seeds": sorted({r.seed for r in results}),
        "metrics": METRICS,
        "paired_comparison_metrics": PAIRED_COMPARISON_METRICS,
        "statistical_notes": [
            "Confidence intervals are normal-approximation 95% intervals over deterministic seeded task variants.",
            "Paired effects compare architectures within the same task variant and budget regime.",
            "Synthetic deterministic results should be reported as controlled simulation evidence, not human or real-model generalization.",
        ],
    }


def write_publication_analysis(out_dir: Path, results: list[RunResult]) -> None:
    stats_rows = statistical_summary(results)
    pareto_rows = pareto_frontier(results)
    paired_rows = paired_effects(results)
    manifest = methods_manifest(results)
    payload = {
        "methods_manifest": manifest,
        "statistical_summary": stats_rows,
        "pareto_frontier": pareto_rows,
        "paired_effects": paired_rows,
    }
    (out_dir / "publication_analysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_dir / "methods_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _write_csv(out_dir / "statistical_summary.csv", stats_rows)
    _write_csv(out_dir / "pareto_frontier.csv", pareto_rows)
    _write_csv(out_dir / "paired_effects.csv", paired_rows)
    _write_pareto_svg(
        out_dir / "pareto_success_cost.svg",
        pareto_rows,
        "mean_success",
        "Success vs. token cost",
    )
    _write_pareto_svg(
        out_dir / "pareto_delayed_recall_cost.svg",
        pareto_rows,
        "mean_delayed_recall_success",
        "Delayed recall vs. token cost",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_pareto_svg(
    path: Path, rows: list[dict[str, Any]], y_key: str, title: str
) -> None:
    if not rows:
        return
    width, height = 900, 560
    left, right, top, bottom = 90, 40, 55, 85
    xs = [float(r["mean_cost"]) for r in rows]
    ys = [float(r[y_key]) for r in rows]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = 0.0, max(1.0, max(ys))

    def sx(x: float) -> float:
        if max_x == min_x:
            return left + (width - left - right) / 2
        return left + (x - min_x) / (max_x - min_x) * (width - left - right)

    def sy(y: float) -> float:
        return height - bottom - (y - min_y) / (max_y - min_y) * (height - top - bottom)

    efficient = sorted(
        (r for r in rows if r["pareto_efficient"]), key=lambda r: float(r["mean_cost"])
    )
    line = " ".join(
        f"{sx(float(r['mean_cost'])):.1f},{sy(float(r[y_key])):.1f}" for r in efficient
    )
    circles = []
    for r in rows:
        x = sx(float(r["mean_cost"]))
        y = sy(float(r[y_key]))
        color = "#1677ff" if r["pareto_efficient"] else "#8c8c8c"
        radius = 7 if r["pareto_efficient"] else 5
        label = str(r["architecture"]).replace("_", " ")
        circles.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}" />'
            f'<text x="{x + 9:.1f}" y="{y - 7:.1f}" font-size="12" fill="#262626">{label}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{width / 2}" y="30" text-anchor="middle" font-size="22" font-family="Arial" font-weight="700">{title}</text>
  <line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#595959"/>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#595959"/>
  <text x="{width / 2}" y="{height - 25}" text-anchor="middle" font-size="15" font-family="Arial">Mean token cost</text>
  <text x="25" y="{height / 2}" transform="rotate(-90 25 {height / 2})" text-anchor="middle" font-size="15" font-family="Arial">{y_key.replace("_", " ").title()}</text>
  <text x="{left}" y="{height - bottom + 22}" text-anchor="middle" font-size="12" font-family="Arial">{min_x:.0f}</text>
  <text x="{width - right}" y="{height - bottom + 22}" text-anchor="middle" font-size="12" font-family="Arial">{max_x:.0f}</text>
  <text x="{left - 10}" y="{height - bottom + 4}" text-anchor="end" font-size="12" font-family="Arial">0.0</text>
  <text x="{left - 10}" y="{top + 4}" text-anchor="end" font-size="12" font-family="Arial">{max_y:.1f}</text>
  <polyline points="{line}" fill="none" stroke="#1677ff" stroke-width="2.5" stroke-dasharray="5 4"/>
  {"".join(circles)}
  <text x="{width - right}" y="{top}" text-anchor="end" font-size="12" fill="#1677ff" font-family="Arial">blue = Pareto efficient</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")
