from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from baham.config import agent_model, load_dotenv
from baham.experiment_protocol import protocol_card
from baham.costing import annotate_token_step_split, mean_tokens_per_step
from baham.coding_evaluation import aggregate_by_architecture, run_coding_evaluation
from baham.forex_evaluation import run_forex_evaluation
from baham.models import Architecture, BudgetRegime
from baham.agents.base import AgentRunResult
from baham.agents.coding_agent import run_coding_agent
from baham.agents.forex import (
    SUITE_TASK_ID,
    forex_suite_eval_row,
    load_forex_tasks,
    run_forex_agent,
    run_forex_task,
    summarize_forex_suite,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

ARCHITECTURE_LABELS = {
    "fixed_rag": "Budgeted Retrieval",
    "hiagent": "HiAgent",
    "agentic_plan_caching": "Agentic Plan Caching",
    "baham": "BA-HAM",
    "baham_utility": "BA-HAM Utility Twin",
    "Budgeted Retrieval": "Budgeted Retrieval",
    "HiAgent": "HiAgent",
    "Agentic Plan Caching": "Agentic Plan Caching",
    "BA-HAM": "BA-HAM",
    "BA-HAM Utility Twin": "BA-HAM Utility Twin",
}
BENCHMARK_ARCHITECTURES = set(ARCHITECTURE_LABELS)

REPRODUCIBLE_ARCHITECTURES = {
    "fixed_rag": Architecture.FIXED_RAG,  # legacy/internal key
    "Budgeted Retrieval": Architecture.FIXED_RAG,
    "hiagent": Architecture.HIAGENT,
    "HiAgent": Architecture.HIAGENT,
    "agentic_plan_caching": Architecture.AGENTIC_PLAN_CACHING,
    "Agentic Plan Caching": Architecture.AGENTIC_PLAN_CACHING,
    "baham": Architecture.BAHAM,
    "BA-HAM": Architecture.BAHAM,
    "baham_utility": Architecture.BAHAM_UTILITY,
    "BA-HAM Utility Twin": Architecture.BAHAM_UTILITY,
}
CANONICAL_ARCHITECTURE_KEYS = {
    "fixed_rag": "fixed_rag",
    "Budgeted Retrieval": "fixed_rag",
    "hiagent": "hiagent",
    "HiAgent": "hiagent",
    "agentic_plan_caching": "agentic_plan_caching",
    "Agentic Plan Caching": "agentic_plan_caching",
    "baham": "baham",
    "BA-HAM": "baham",
    "baham_utility": "baham_utility",
    "BA-HAM Utility Twin": "baham_utility",
}
AGENT_ARCHITECTURES = set(CANONICAL_ARCHITECTURE_KEYS)
AGENT_BUDGET_REGIMES = {r.value for r in BudgetRegime}
AGENT_ORCHESTRATORS = {"langgraph", "legacy"}

# Long-horizon app-building tasks default to 80+ steps; locally served models (e.g.
# Ollama) have no per-token API cost, so the interactive endpoint allows very long
# horizons for extended agent runs.
MAX_AGENT_STEPS = 2000
DEFAULT_AGENT_STEPS = 80
LONG_HORIZON_TASKS = PROJECT_ROOT / "data" / "tasks" / "long_horizon_apps.jsonl"
LONG_HORIZON_FOREX_TASKS = PROJECT_ROOT / "data" / "tasks" / "long_horizon_forex.jsonl"
BUILD_TEMPLATES_DIR = PROJECT_ROOT / "data" / "build_templates"
DEFAULT_BUILD_TEMPLATE = "minimal_python"
# App-building playground runs write into an isolated workspace under outputs/
# (a mounted Docker volume) so the agent never mutates the project repository.
PLAYGROUND_BUILDS_DIR = OUTPUTS_DIR / "playground_builds"
# Map the API agent_type to the evidence source shown on the results page.
AGENT_EVIDENCE_TYPE = {"forex": "forex_agent", "coding": "app_build_agent"}


def _agent_runs_dir() -> Path:
    """Directory where each live agent run is persisted for the results page.

    Derived from ``OUTPUTS_DIR`` at call time so tests can redirect all
    persistence by patching a single ``OUTPUTS_DIR``.
    """
    return OUTPUTS_DIR / "agent_runs"


def _available_build_templates() -> list[str]:
    if not BUILD_TEMPLATES_DIR.is_dir():
        return [DEFAULT_BUILD_TEMPLATE]
    return sorted(p.name for p in BUILD_TEMPLATES_DIR.iterdir() if p.is_dir())


def _slugify(value: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in value.strip().lower())
    slug = "_".join(filter(None, slug.split("_")))
    return slug[:60] or "app"


_DEFAULT_EXPERIMENT_SLUG = "experiment"

AGENT_LABELS = {
    "coding": "App Build Agent",
    "forex": "Forex Portfolio Manager",
}


def _experiment_run_name(experiment: str | None, agent_type: str = "coding") -> str:
    """Normalize a user experiment name into ``playground_{agent}_{slug}``.

    Agent type is always part of the saved experiment identity so coding and
    forex runs never share a group. Architecture is stored in the per-run
    directory suffix (``__<architecture>``).
    """
    raw = _slugify(experiment or _DEFAULT_EXPERIMENT_SLUG)
    if raw.startswith("playground_"):
        raw = raw[len("playground_") :]
    agent_prefix = f"{agent_type}_"
    if raw.startswith(agent_prefix):
        raw = raw[len(agent_prefix) :]
    if not raw:
        raw = _DEFAULT_EXPERIMENT_SLUG
    return f"playground_{agent_type}_{raw}"


def _experiment_short_name(base: str) -> str:
    """User-facing slug extracted from a playground experiment base."""
    if base.startswith("playground_"):
        base = base[len("playground_") :]
    for prefix in ("coding_", "forex_"):
        if base.startswith(prefix):
            return base[len(prefix) :] or _DEFAULT_EXPERIMENT_SLUG
    return base or _DEFAULT_EXPERIMENT_SLUG


def _agent_type_from_base(base: str) -> str | None:
    """Infer agent type from a playground experiment base name."""
    if base.startswith("playground_coding_"):
        return "coding"
    if base.startswith("playground_forex_"):
        return "forex"
    return None


def _experiment_arch_run_name(base: str, architecture: str) -> str:
    """Per-architecture experiment run directory: ``<base>__<architecture>``.

    Each architecture is recorded into its own experiment so the Results page
    can load a single architecture's experiment directly, while a group of
    ``base__*`` runs forms one comparable experiment.
    """
    return f"{base}__{architecture}"


def _split_experiment_run(run_name: str) -> tuple[str, str] | None:
    """Return ``(base, architecture)`` if ``run_name`` is a per-arch experiment."""
    if "__" not in run_name:
        return None
    base, _, suffix = run_name.rpartition("__")
    arch_values = {a.value for a in Architecture}
    if base.startswith("playground_") and suffix in arch_values:
        return base, suffix
    return None


def _append_experiment_row(
    run_name: str,
    row: dict[str, Any],
    *,
    base: str | None = None,
    architecture: str | None = None,
    agent_type: str | None = None,
    replace: bool = False,
) -> int:
    """Append one coding run into a dashboard-compatible experiment directory.

    Persists ``summary.json`` (source of truth), ``summary.csv`` (dashboard
    reader), and a ``manifest.json`` tagged ``playground_experiment``. Returns
    the total row count after appending.
    """
    import csv as _csv

    out_dir = OUTPUTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "summary.json"
    rows: list[dict[str, Any]] = []
    if summary_json.exists() and not replace:
        try:
            existing = json.loads(summary_json.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                rows = existing
        except json.JSONDecodeError:
            rows = []
    rows.append(row)
    summary_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fieldnames = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([_csv_safe_row(r) for r in rows])

    manifest: dict[str, Any] = {
        **protocol_card(),
        "kind": "playground_experiment",
        "run": run_name,
        "row_count": len(rows),
        "architectures": sorted({str(r.get("architecture", "")) for r in rows}),
        "tasks": sorted({str(r.get("task_id", "")) for r in rows}),
    }
    if base is not None:
        manifest["experiment_base"] = base
        manifest["experiment_name"] = _experiment_short_name(base)
    if architecture is not None:
        manifest["architecture"] = architecture
        manifest["architecture_label"] = ARCHITECTURE_LABELS.get(
            architecture, architecture
        )
    if agent_type is not None:
        manifest["agent_type"] = agent_type
        manifest["agent_label"] = AGENT_LABELS.get(agent_type, agent_type)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return len(rows)


def _safe_run_dir(run: str) -> Path:
    if not run or "/" in run or ".." in run:
        raise HTTPException(status_code=400, detail="Invalid run name")
    path = OUTPUTS_DIR / run
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run}")
    return path


def _run_evidence_type(run: str) -> str:
    manifest = _safe_run_dir(run) / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            kind = data.get("kind")
            if kind == "real_world_empirical":
                return "real_world_empirical"
            if kind == "long_horizon_coding_eval":
                return "long_horizon_coding_eval"
            if kind == "long_horizon_forex_eval":
                return "long_horizon_forex_eval"
            if kind == "playground_experiment":
                return "playground_experiment"
        except json.JSONDecodeError:
            pass
    if run.startswith("empirical_"):
        return "real_world_empirical"
    if run.startswith("coding_eval"):
        return "long_horizon_coding_eval"
    if run.startswith("forex_eval"):
        return "long_horizon_forex_eval"
    if run.startswith("playground_"):
        return "playground_experiment"
    return "legacy"


def _csv_safe_row(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize list/dict cells so DictWriter can persist summary.csv."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, dict)):
            out[key] = json.dumps(value)
        else:
            out[key] = value
    return out


def _parse_csv_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text[:1] in {"[", "{"}:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    try:
        return float(text) if "." in text else int(text)
    except (TypeError, ValueError):
        return value


def _load_rows(run: str) -> list[dict[str, Any]]:
    """Load experiment rows, preferring summary.json (keeps step token lists)."""
    out_dir = _safe_run_dir(run)
    summary_json = out_dir / "summary.json"
    if summary_json.exists():
        try:
            data = json.loads(summary_json.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    path = out_dir / "summary.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404, detail=f"summary.csv not found for run: {run}"
        )
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key in {"task_id", "architecture", "budget_regime", "stress"}:
                continue
            row[key] = _parse_csv_cell(value)
    return rows


def _normalize_step_token_costs(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    costs: list[int] = []
    for item in value:
        try:
            costs.append(max(0, int(item)))
        except (TypeError, ValueError):
            costs.append(0)
    return costs


def _backfill_step_tokens_from_agent_runs(
    rows: list[dict[str, Any]], *, agent_type: str
) -> None:
    """Attach step token series from persisted agent runs when missing on rows.

    Matches on architecture + total token_cost + step count (unique enough for
    playground forex/coding experiments). Mutates rows in place.
    """
    runs_dir = _agent_runs_dir()
    if not runs_dir.is_dir():
        return
    catalog: list[dict[str, Any]] = []
    for path in sorted(
        runs_dir.glob(f"{agent_type}_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        logs = payload.get("logs") or []
        costs = []
        for log in logs:
            try:
                costs.append(max(0, int(log.get("token_cost") or 0)))
            except (TypeError, ValueError):
                costs.append(0)
        if not costs:
            continue
        catalog.append(
            {
                "architecture": str(
                    payload.get("architecture_key") or payload.get("architecture") or ""
                ),
                "token_cost": int(payload.get("token_cost") or 0),
                "steps": int(payload.get("steps") or len(logs)),
                "step_token_costs": costs,
            }
        )
    for row in rows:
        if _normalize_step_token_costs(row.get("step_token_costs")):
            continue
        arch = str(row.get("architecture_key") or row.get("architecture") or "")
        # Rows may already be label-mapped ("BA-HAM"); accept either form.
        arch_key = arch
        for key, label in (
            ("fixed_rag", "Budgeted Retrieval"),
            ("baham", "BA-HAM"),
            ("hiagent", "HiAgent"),
            ("agentic_plan_caching", "Agentic Plan Caching"),
        ):
            if arch in {key, label}:
                arch_key = key
                break
        try:
            token_cost = int(row.get("token_cost") or 0)
            steps = int(row.get("horizon_steps") or 0)
        except (TypeError, ValueError):
            continue
        for candidate in catalog:
            if candidate["architecture"] != arch_key:
                continue
            if candidate["token_cost"] != token_cost:
                continue
            if steps and candidate["steps"] != steps:
                continue
            row["step_token_costs"] = candidate["step_token_costs"]
            break


def _align_token_step_curves(curves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Truncate every architecture to the shortest completed step count.

    Comparison charts must use the same x-axis. Architectures that finish
    early otherwise stretch farther than others and make the overlay unfair.
    """
    lengths = [len(c.get("points") or []) for c in curves]
    if len(lengths) < 2:
        return curves
    shared = min(lengths)
    if shared <= 0:
        return curves
    aligned: list[dict[str, Any]] = []
    for curve in curves:
        points = list(curve.get("points") or [])[:shared]
        aligned.append({**curve, "points": points, "aligned_steps": shared})
    return aligned


def _token_step_curves(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean cumulative token curves per architecture for the Results chart.

    Each point is the average cumulative token total at that step index across
    runs that reached the step. Also exposes mean per-step cost for tooltips.
    Full per-architecture series are returned; the Results comparison chart
    aligns them to a shared step count in the frontend.
    """
    by_arch: dict[str, list[list[int]]] = defaultdict(list)
    for row in rows:
        costs = _normalize_step_token_costs(row.get("step_token_costs"))
        if not costs:
            continue
        label = str(row.get("architecture") or "")
        by_arch[label].append(costs)

    # Stable display order for the comparison chart.
    order = ["BA-HAM", "Budgeted Retrieval", "HiAgent", "Agentic Plan Caching"]
    curves: list[dict[str, Any]] = []
    for label in order + sorted(k for k in by_arch if k not in order):
        series_list = by_arch.get(label) or []
        if not series_list:
            continue
        # Use the shortest run of this architecture so means stay on a
        # complete prefix instead of mixing finished and unfinished tails.
        shared_len = min(len(s) for s in series_list)
        points: list[dict[str, Any]] = []
        for idx in range(shared_len):
            step_vals = [s[idx] for s in series_list]
            cum_vals = [sum(s[: idx + 1]) for s in series_list]
            points.append(
                {
                    "step": idx + 1,
                    "tokens": round(sum(step_vals) / len(step_vals), 1),
                    "cumulative": round(sum(cum_vals) / len(cum_vals), 1),
                }
            )
        curves.append(
            {
                "architecture": label,
                "runs": len(series_list),
                "points": points,
            }
        )
    return curves


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _mean_delayed_recall(group: list[dict[str, Any]]) -> float | None:
    """Average delayed recall only over rows where it was actually measured.

    Rows without ``delayed_recall_measured`` (legacy eval CSVs written before the
    flag existed) are treated as measured. Playground rows always write the flag,
    so unmeasured agent runs (value 0) are excluded and do not drag the mean to 0.
    """
    values: list[float] = []
    for r in group:
        if "delayed_recall_measured" in r:
            if int(r["delayed_recall_measured"]) != 1:
                continue
        values.append(float(r["delayed_recall_success"]))
    return _mean(values) if values else None


def _canonical_architecture_key(value: str) -> str:
    return CANONICAL_ARCHITECTURE_KEYS.get(value, value)


def _benchmark_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    benchmark_rows = []
    for row in rows:
        architecture = str(row.get("architecture", ""))
        if architecture not in BENCHMARK_ARCHITECTURES:
            continue
        key = _canonical_architecture_key(architecture)
        labeled = dict(row)
        labeled["architecture_key"] = key
        labeled["architecture"] = ARCHITECTURE_LABELS[architecture]
        benchmark_rows.append(labeled)
    return benchmark_rows


def _shared_horizon_from_rows(rows: list[dict[str, Any]]) -> int:
    """Shortest completed horizon after the token/step split is annotated."""
    annotated = []
    for row in rows:
        value = row.get("shared_horizon_steps")
        if value in (None, ""):
            continue
        try:
            steps = int(value)
        except (TypeError, ValueError):
            continue
        if steps > 0:
            annotated.append(steps)
    if annotated:
        return min(annotated)
    raw = []
    for row in rows:
        try:
            steps = int(row.get("horizon_steps") or 0)
        except (TypeError, ValueError):
            continue
        if steps > 0:
            raw.append(steps)
    return min(raw) if raw else 0


def _optional_mean(group: list[dict[str, Any]], key: str) -> float | None:
    values = []
    for row in group:
        value = row.get(key)
        if value is None or value == "":
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return _mean(values) if values else None


def _aggregate(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(row)
    out = []
    for key, group in grouped.items():
        per_step = []
        for row in group:
            recorded = row.get("mean_tokens_per_step")
            if recorded not in (None, ""):
                try:
                    per_step.append(float(recorded))
                    continue
                except (TypeError, ValueError):
                    pass
            per_step.append(
                mean_tokens_per_step(
                    row.get("token_cost") or 0, int(row.get("horizon_steps") or 0)
                )
            )
        out.append(
            {
                group_key: key,
                "runs": len(group),
                "mean_success": _mean([float(r["success"]) for r in group]),
                "mean_delayed_recall_success": _mean_delayed_recall(group),
                "mean_cost": _mean([float(r["token_cost"]) for r in group]),
                "mean_robustness": _mean([float(r["robustness"]) for r in group]),
                "mean_cost_normalized_success": _mean(
                    [float(r["cost_normalized_success"]) for r in group]
                ),
                "mean_horizon_steps": _mean([float(r["horizon_steps"]) for r in group]),
                "mean_tokens_per_step": _mean(per_step),
                "mean_shared_horizon_steps": _optional_mean(
                    group, "shared_horizon_steps"
                ),
                "mean_tokens_at_shared_horizon": _optional_mean(
                    group, "tokens_at_shared_horizon"
                ),
                "mean_tail_tokens": _optional_mean(group, "tail_tokens"),
                "mean_extra_steps": _optional_mean(group, "extra_steps"),
                "actions": next(
                    (
                        list(r.get("actions") or [])
                        for r in reversed(group)
                        if r.get("actions")
                    ),
                    [],
                ),
            }
        )
    return sorted(out, key=lambda r: r["mean_cost_normalized_success"], reverse=True)


app = FastAPI(
    title="BA-HAM Results Dashboard API",
    description="FastAPI backend for Budget-Aware Memory Architectures evaluation results.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/runs")
def runs() -> list[dict[str, Any]]:
    items = []
    for path in sorted(OUTPUTS_DIR.glob("*")):
        if path.is_dir() and (path / "summary.csv").exists():
            rows = _benchmark_rows(_load_rows(path.name))
            if not rows or "horizon_steps" not in rows[0]:
                # Older pilot outputs predate the dashboard schema or do not contain the selected benchmarks.
                continue
            items.append(
                {
                    "name": path.name,
                    "rows": len(rows),
                    "evidence_type": _run_evidence_type(path.name),
                    "architectures": sorted({r["architecture"] for r in rows}),
                    "tasks": sorted({r["task_id"] for r in rows}),
                    "max_horizon_steps": max(int(r["horizon_steps"]) for r in rows)
                    if rows
                    else 0,
                }
            )
    return items


@app.get("/api/results/{run}")
def results(run: str) -> dict[str, Any]:
    rows = annotate_token_step_split(_benchmark_rows(_load_rows(run)))
    long_rows = [r for r in rows if int(r["horizon_steps"]) >= 10]
    return {
        "run": run,
        "evidence_type": _run_evidence_type(run),
        "rows": rows,
        "summary": {
            "row_count": len(rows),
            "architecture_count": len({r["architecture"] for r in rows}),
            "task_count": len({r["task_id"] for r in rows}),
            "max_horizon_steps": max(int(r["horizon_steps"]) for r in rows)
            if rows
            else 0,
            "long_horizon_rows": len(long_rows),
            "mean_success": _mean([float(r["success"]) for r in rows]),
            "mean_cost": _mean([float(r["token_cost"]) for r in rows]),
            "mean_delayed_recall_success": _mean_delayed_recall(rows),
            "shared_horizon_steps": _shared_horizon_from_rows(rows),
        },
        "by_architecture": _aggregate(rows, "architecture"),
        "by_budget_regime": _aggregate(rows, "budget_regime"),
        "by_stress": _aggregate(rows, "stress"),
        "long_horizon_by_architecture": _aggregate(long_rows, "architecture")
        if long_rows
        else [],
    }


@app.post("/api/coding-eval")
def run_coding_eval(
    architectures: str = Query(
        "Budgeted Retrieval,HiAgent,Agentic Plan Caching,BA-HAM"
    ),
    limit: int = Query(1, ge=1, le=10),
) -> dict[str, Any]:
    requested = [a.strip() for a in architectures.split(",") if a.strip()]
    invalid = [a for a in requested if a not in REPRODUCIBLE_ARCHITECTURES]
    if invalid:
        raise HTTPException(
            status_code=400, detail=f"Invalid architectures: {', '.join(invalid)}"
        )
    ordered = list(dict.fromkeys(_canonical_architecture_key(a) for a in requested))
    run_name = f"coding_eval_{'_vs_'.join(ordered)}"
    out_dir = OUTPUTS_DIR / run_name
    rows = run_coding_evaluation(
        LONG_HORIZON_TASKS,
        out_dir,
        architectures=[REPRODUCIBLE_ARCHITECTURES[a] for a in ordered],
        limit=limit,
    )
    agg = aggregate_by_architecture(rows)
    return {
        "run": run_name,
        "architectures": [ARCHITECTURE_LABELS[a] for a in ordered],
        "rows": len(rows),
        "summary": agg,
    }


@app.get("/api/coding-tasks")
def coding_tasks() -> list[dict[str, Any]]:
    from baham.agents.coding import load_coding_tasks

    return [
        {
            "task_id": t.task_id,
            "goal": t.goal,
            "max_steps": t.max_steps,
            "allow_write": t.allow_write,
            "verify_tests": t.verify_tests,
        }
        for t in load_coding_tasks(LONG_HORIZON_TASKS)
    ]


@app.get("/api/forex-tasks")
def forex_tasks() -> list[dict[str, Any]]:
    from baham.agents.forex import load_forex_tasks

    if not LONG_HORIZON_FOREX_TASKS.is_file():
        return []
    return [
        {
            "task_id": t.task_id,
            "goal": t.goal,
            "max_steps": t.max_steps,
            "allow_orders": t.allow_orders,
            "max_units": t.max_units,
            "long_horizon": t.long_horizon,
            "success_checks": t.success_checks,
            "early_checks": t.early_checks,
        }
        for t in load_forex_tasks(LONG_HORIZON_FOREX_TASKS)
    ]


@app.post("/api/forex-eval")
def run_forex_eval(
    architectures: str = Query(
        "Budgeted Retrieval,HiAgent,Agentic Plan Caching,BA-HAM"
    ),
    limit: int = Query(1, ge=1, le=18),
) -> dict[str, Any]:
    requested = [a.strip() for a in architectures.split(",") if a.strip()]
    invalid = [a for a in requested if a not in REPRODUCIBLE_ARCHITECTURES]
    if invalid:
        raise HTTPException(
            status_code=400, detail=f"Invalid architectures: {', '.join(invalid)}"
        )
    ordered = list(dict.fromkeys(_canonical_architecture_key(a) for a in requested))
    run_name = f"forex_eval_{'_vs_'.join(ordered)}"
    out_dir = OUTPUTS_DIR / run_name
    rows = run_forex_evaluation(
        LONG_HORIZON_FOREX_TASKS,
        out_dir,
        architectures=[REPRODUCIBLE_ARCHITECTURES[a] for a in ordered],
        limit=limit,
    )
    agg = aggregate_by_architecture(rows)
    return {
        "run": run_name,
        "architectures": [ARCHITECTURE_LABELS[a] for a in ordered],
        "rows": len(rows),
        "summary": agg,
    }


@app.get("/api/logs/{run}")
def logs(
    run: str,
    task_id: str = Query(...),
    budget_regime: str = Query(...),
    architecture: str = Query(...),
) -> list[dict[str, Any]]:
    path = _safe_run_dir(run) / f"{task_id}_{budget_regime}_{architecture}.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Log not found: {path.name}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class AgentRunRequest(BaseModel):
    agent_type: str = Field(..., description="coding or forex")
    goal: str = Field(..., description="The goal/task for the agent")
    architecture: str = Field(
        "baham",
        description="Budgeted Retrieval, BA-HAM, BA-HAM Utility Twin, HiAgent, or Agentic Plan Caching",
    )
    budget_regime: str = Field("balanced", description="strict, balanced, or generous")
    model: str | None = Field(None, description="LLM model name")
    max_steps: int = Field(
        DEFAULT_AGENT_STEPS,
        ge=1,
        le=MAX_AGENT_STEPS,
        description=f"Step horizon for the agent run (1-{MAX_AGENT_STEPS})",
    )
    orchestrator: str = Field(
        "langgraph", description="Agent loop orchestrator: langgraph or legacy"
    )
    allow_write: bool = Field(False, description="Allow file writes for coding agent")
    verify_tests: bool = Field(False, description="Verify tests for coding agent")
    allow_orders: bool = Field(False, description="Allow live orders for forex agent")
    max_units: int = Field(
        1000, ge=1, description="Max units per order for forex agent"
    )
    build_template: str | None = Field(
        None,
        description="Scaffold template for app-building coding runs "
        "(e.g. react_django, minimal_python)",
    )
    app_name: str | None = Field(
        None, description="Name for the built application workspace"
    )
    record: bool = Field(
        True,
        description="Record this coding run into a dashboard experiment",
    )
    experiment: str | None = Field(
        None,
        description="Experiment name to append recorded runs to (default playground_experiment)",
    )
    success_checks: list[str] | None = Field(
        None,
        description="Optional substrings scored against final_answer for task success",
    )
    early_checks: list[str] | None = Field(
        None,
        description="Optional substrings for delayed-recall scoring (forex tasks)",
    )
    task_id: str | None = Field(
        None, description="Optional task id from long-horizon task JSONL"
    )
    long_horizon: bool = Field(
        False,
        description="Forex: use multi-phase prompt (finish when goal is done)",
    )

    @field_validator("agent_type")
    @classmethod
    def validate_agent_type(cls, value: str) -> str:
        if value not in {"coding", "forex"}:
            raise ValueError("agent_type must be 'coding' or 'forex'")
        return value

    @field_validator("architecture")
    @classmethod
    def validate_architecture(cls, value: str) -> str:
        if value not in AGENT_ARCHITECTURES:
            raise ValueError(
                "architecture must be Budgeted Retrieval, BA-HAM, "
                "BA-HAM Utility Twin, HiAgent, or Agentic Plan Caching"
            )
        return _canonical_architecture_key(value)

    @field_validator("budget_regime")
    @classmethod
    def validate_budget_regime(cls, value: str) -> str:
        if value not in AGENT_BUDGET_REGIMES:
            raise ValueError("budget_regime must be strict, balanced, or generous")
        return value

    @field_validator("orchestrator")
    @classmethod
    def validate_orchestrator(cls, value: str) -> str:
        if value not in AGENT_ORCHESTRATORS:
            raise ValueError("orchestrator must be langgraph or legacy")
        return value

    @field_validator("build_template")
    @classmethod
    def validate_build_template(cls, value: str | None) -> str | None:
        if value is None:
            return None
        available = _available_build_templates()
        if value not in available:
            raise ValueError(f"build_template must be one of: {', '.join(available)}")
        return value


def _long_horizon_telemetry(result: AgentRunResult, max_steps: int) -> dict[str, Any]:
    """Summarize long-horizon memory behavior from an agent run.

    These signals let the dashboard show whether the agent actually exercised a
    long horizon (steps vs. budgeted horizon), how much memory it retrieved and
    reused across steps, and its cost-normalized efficiency, rather than only
    raw step and token totals.
    """
    logs = result.logs
    retrieved_per_step = [len(log.retrieved_ids) for log in logs]
    unique_ids: set[str] = set()
    for log in logs:
        unique_ids.update(log.retrieved_ids)
    steps = result.steps or len(logs)
    total_retrieved = sum(retrieved_per_step)
    success_value = 1.0 if result.success else 0.0
    return {
        "horizon_steps": steps,
        "max_steps": max_steps,
        "horizon_utilization": round(steps / max_steps, 4) if max_steps else 0.0,
        "completed_via_finish": any(log.action == "finish" for log in logs),
        "tool_calls": sum(
            1 for log in logs if log.action not in {"finish", "parse_error"}
        ),
        "parse_errors": sum(1 for log in logs if log.action == "parse_error"),
        "retrieval_calls": total_retrieved,
        "unique_memory_items_retrieved": len(unique_ids),
        "mean_retrieved_per_step": round(total_retrieved / max(1, len(logs)), 4),
        "memory_reuse_ratio": round(1 - (len(unique_ids) / total_retrieved), 4)
        if total_retrieved
        else 0.0,
        "mean_tokens_per_step": round(result.token_cost / max(1, steps), 2),
        "cost_normalized_success": round(success_value / max(1, result.token_cost), 8),
    }


def _serialize_agent_result(
    result: AgentRunResult,
    agent_type: str,
    *,
    max_steps: int,
    orchestrator: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Build a uniform long-horizon-aware response for any real agent run."""
    protocol = protocol_card(
        model=getattr(result, "model", None),
        temperature=getattr(result, "temperature", None),
        tokenizer=getattr(result, "tokenizer", None),
        token_cost_source=getattr(result, "token_cost_source", None),
    )
    return {
        "agent_type": agent_type,
        "run_id": result.run_id,
        "goal": result.goal,
        "architecture_key": result.architecture,
        "architecture": ARCHITECTURE_LABELS.get(
            result.architecture, result.architecture
        ),
        "budget_regime": result.budget_regime,
        "success": result.success,
        "final_answer": result.final_answer,
        "steps": result.steps,
        "token_cost": result.token_cost,
        "model": protocol["model"],
        "temperature": protocol["temperature"],
        "tokenizer": protocol["tokenizer"],
        "token_cost_source": protocol["token_cost_source"],
        "long_horizon": _long_horizon_telemetry(result, max_steps),
        "logs": [log.__dict__ for log in result.logs],
        "extra": {"orchestrator": orchestrator, **protocol, **extra},
    }


def _persist_agent_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Save a live agent run so it appears as evidence on the results page.

    Returns the payload augmented with ``id`` and ``created_at``.
    """
    runs_dir = _agent_runs_dir()
    runs_dir.mkdir(parents=True, exist_ok=True)
    agent_type = payload.get("agent_type", "agent")
    run_id = payload.get("run_id") or datetime.now(UTC).strftime("%H%M%S%f")
    stored_id = f"{agent_type}_{run_id}"
    stored = dict(payload)
    stored["id"] = stored_id
    stored["evidence_type"] = AGENT_EVIDENCE_TYPE.get(agent_type, "agent")
    stored["created_at"] = datetime.now(UTC).isoformat()
    (runs_dir / f"{stored_id}.json").write_text(
        json.dumps(stored, indent=2), encoding="utf-8"
    )
    return stored


def _agent_run_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Compact list-view row for a persisted agent run."""
    return {
        "id": data.get("id"),
        "agent_type": data.get("agent_type"),
        "evidence_type": data.get("evidence_type"),
        "goal": data.get("goal", ""),
        "success": bool(data.get("success", False)),
        "steps": data.get("steps", 0),
        "token_cost": data.get("token_cost", 0),
        "architecture": data.get("architecture"),
        "created_at": data.get("created_at"),
        "tools": [log.get("action") for log in data.get("logs", [])],
        "result_note": (data.get("final_answer") or "").strip()[:220],
    }


@app.get("/api/agent-runs")
def agent_runs(agent_type: str | None = Query(None)) -> list[dict[str, Any]]:
    """List persisted live agent runs, newest first, optionally filtered."""
    items: list[dict[str, Any]] = []
    runs_dir = _agent_runs_dir()
    if not runs_dir.is_dir():
        return items
    for path in runs_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if agent_type and data.get("agent_type") != agent_type:
            continue
        items.append(_agent_run_summary(data))
    items.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return items


@app.get("/api/agent-run/{run_id}")
def agent_run_detail(run_id: str) -> dict[str, Any]:
    """Full stored payload for a single persisted agent run."""
    if "/" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="Invalid run id")
    path = _agent_runs_dir() / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Agent run not found: {run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.delete("/api/agent-run/{run_id}")
def delete_agent_run(run_id: str) -> dict[str, Any]:
    if "/" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="Invalid run id")
    path = _agent_runs_dir() / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Agent run not found: {run_id}")
    path.unlink()
    return {"deleted": run_id}


@app.get("/api/agent/defaults")
def agent_defaults() -> dict[str, Any]:
    from baham.agents.forex import DEFAULT_LONG_HORIZON_MAX_STEPS

    forex_task_count = 0
    if LONG_HORIZON_FOREX_TASKS.is_file():
        from baham.agents.forex import load_forex_tasks

        forex_task_count = len(load_forex_tasks(LONG_HORIZON_FOREX_TASKS))
    return {
        "model": agent_model(),
        "max_steps": DEFAULT_AGENT_STEPS,
        "max_steps_ceiling": MAX_AGENT_STEPS,
        "forex_long_horizon_max_steps": DEFAULT_LONG_HORIZON_MAX_STEPS,
        "forex_task_count": forex_task_count,
        "orchestrator": "langgraph",
        "build_templates": _available_build_templates(),
        "default_build_template": DEFAULT_BUILD_TEMPLATE,
    }


def _record_agent_experiment(
    req: AgentRunRequest,
    result: Any,
    agent_type: str,
    workspace: Path | None,
    success_checks: list[str],
    *,
    recall_checks: list[str] | None = None,
) -> dict[str, Any]:
    """Persist any agent run as a dashboard-interpretable experiment row.

    Works for both the coding and forex agents: memory metrics (tokens, steps,
    retrieval, cost-normalized success) are agent-agnostic, so both feed the same
    Results-page comparison. Coding-only fields default sensibly for forex.
    """
    from baham.agents.build_workspace import scan_workspace_text
    from baham.coding_evaluation import measure_agent_delayed_recall, result_to_eval_row
    from dataclasses import asdict

    workspace_text = (
        scan_workspace_text(workspace) if workspace and workspace.exists() else ""
    )
    recall_input = recall_checks if recall_checks is not None else success_checks
    delayed_recall, measured_checks = measure_agent_delayed_recall(
        logs=result.logs,
        final_answer=result.final_answer,
        workspace_text=workspace_text,
        goal=req.goal,
        success_checks=recall_input,
    )
    if getattr(result, "early_checks", None) and delayed_recall is None:
        delayed_recall = getattr(result, "delayed_recall_success", None)

    default_task = req.task_id or (req.app_name if agent_type == "coding" else None)
    row = result_to_eval_row(
        result,
        task_id=_slugify(default_task or req.goal[:40] or agent_type),
        architecture=req.architecture,
        budget_regime=req.budget_regime,
        max_steps=req.max_steps,
        delayed_recall_success=delayed_recall,
    )
    recorded = asdict(row)
    recorded["actions"] = [
        str(getattr(log, "action", "") or "")
        for log in (result.logs or [])
        if str(getattr(log, "action", "") or "").strip()
    ]
    base = _experiment_run_name(req.experiment, agent_type)
    run_name = _experiment_arch_run_name(base, req.architecture)
    row_count = _append_experiment_row(
        run_name,
        recorded,
        base=base,
        architecture=req.architecture,
        agent_type=agent_type,
    )
    return {
        "experiment": run_name,
        "experiment_base": base,
        "experiment_name": _experiment_short_name(base),
        "architecture": req.architecture,
        "architecture_label": ARCHITECTURE_LABELS.get(
            req.architecture, req.architecture
        ),
        "agent_type": agent_type,
        "agent_label": AGENT_LABELS.get(agent_type, agent_type),
        "experiment_rows": row_count,
        "recorded": True,
        "delayed_recall_checks": measured_checks,
    }


def _safe_record_experiment(
    req: AgentRunRequest,
    result: Any,
    agent_type: str,
    workspace: Path | None,
    success_checks: list[str],
    *,
    recall_checks: list[str] | None = None,
) -> dict[str, Any]:
    """Record an experiment without ever discarding a completed agent run.

    Recording is a post-processing step; if persistence fails the (expensive)
    agent result must still be returned. On failure we surface ``recorded=False``
    plus the error so the UI can warn instead of losing the run.
    """
    if not req.record:
        return {"recorded": False}
    try:
        return _record_agent_experiment(
            req,
            result,
            agent_type,
            workspace,
            success_checks,
            recall_checks=recall_checks,
        )
    except Exception as exc:  # noqa: BLE001 - never lose a completed run
        return {"recorded": False, "recording_error": str(exc)}


@app.delete("/api/experiment/{name}")
def reset_experiment(name: str) -> dict[str, Any]:
    """Delete a playground experiment run directory so a clean one can start."""
    import shutil

    run_dir = _safe_run_dir(name)
    manifest = run_dir / "manifest.json"
    kind = ""
    if manifest.exists():
        try:
            kind = json.loads(manifest.read_text(encoding="utf-8")).get("kind", "")
        except json.JSONDecodeError:
            kind = ""
    if kind != "playground_experiment" and not name.startswith("playground_"):
        raise HTTPException(
            status_code=400,
            detail="Only playground_experiment runs can be reset.",
        )
    shutil.rmtree(run_dir)
    return {"reset": name}


def _group_members(base: str) -> list[str]:
    """Per-architecture playground run directories belonging to ``base``."""
    members = []
    for path in sorted(OUTPUTS_DIR.glob(f"{base}__*")):
        if not (path.is_dir() and (path / "summary.csv").exists()):
            continue
        split = _split_experiment_run(path.name)
        if split and split[0] == base:
            members.append(path.name)
    return members


def _playground_bases() -> dict[str, list[str]]:
    """Map each playground experiment base to its per-architecture run members."""
    bases: dict[str, list[str]] = defaultdict(list)
    for path in sorted(OUTPUTS_DIR.glob("playground_*__*")):
        if not (path.is_dir() and (path / "summary.csv").exists()):
            continue
        split = _split_experiment_run(path.name)
        if split:
            bases[split[0]].append(path.name)
    return bases


def _group_agent_type(members: list[str], base: str | None = None) -> str:
    """Agent type for an experiment group."""
    if base:
        inferred = _agent_type_from_base(base)
        if inferred:
            return inferred
    for member in members:
        manifest = OUTPUTS_DIR / member / "manifest.json"
        if not manifest.exists():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        agent_type = data.get("agent_type")
        if agent_type:
            return str(agent_type)
    return "coding"


@app.get("/api/experiment-groups")
def experiment_groups() -> list[dict[str, Any]]:
    """List playground experiment groups (one per base, spanning architectures)."""
    items = []
    for base, members in sorted(_playground_bases().items()):
        rows: list[dict[str, Any]] = []
        for member in members:
            rows.extend(_benchmark_rows(_load_rows(member)))
        if not rows:
            continue
        agent_type = _group_agent_type(members, base)
        items.append(
            {
                "base": base,
                "name": _experiment_short_name(base),
                "agent_type": agent_type,
                "agent_label": AGENT_LABELS.get(agent_type, agent_type),
                "evidence_type": "playground_experiment",
                "architectures": sorted({r["architecture"] for r in rows}),
                "rows": len(rows),
                "runs": len(members),
                "tasks": sorted({r["task_id"] for r in rows}),
                "max_horizon_steps": max(int(r["horizon_steps"]) for r in rows),
            }
        )
    return items


@app.get("/api/experiment-group/{base}")
def experiment_group_results(base: str) -> dict[str, Any]:
    """Merged, dashboard-shaped results across all architectures in a group."""
    if not base or "/" in base or ".." in base:
        raise HTTPException(status_code=400, detail="Invalid experiment base")
    members = _group_members(base)
    if not members:
        raise HTTPException(status_code=404, detail=f"No experiment group: {base}")
    rows: list[dict[str, Any]] = []
    for member in members:
        rows.extend(_benchmark_rows(_load_rows(member)))
    long_rows = [r for r in rows if int(r["horizon_steps"]) >= 10]
    agent_type = _group_agent_type(members, base)
    _backfill_step_tokens_from_agent_runs(rows, agent_type=agent_type)
    rows = annotate_token_step_split(rows)
    return {
        "run": base,
        "name": _experiment_short_name(base),
        "evidence_type": "playground_experiment",
        "agent_type": agent_type,
        "agent_label": AGENT_LABELS.get(agent_type, agent_type),
        "rows": rows,
        "summary": {
            "row_count": len(rows),
            "architecture_count": len({r["architecture"] for r in rows}),
            "task_count": len({r["task_id"] for r in rows}),
            "max_horizon_steps": max(
                (int(r["horizon_steps"]) for r in rows), default=0
            ),
            "long_horizon_rows": len(long_rows),
            "mean_success": _mean([float(r["success"]) for r in rows]),
            "mean_cost": _mean([float(r["token_cost"]) for r in rows]),
            "mean_delayed_recall_success": _mean_delayed_recall(rows),
            "shared_horizon_steps": _shared_horizon_from_rows(rows),
        },
        "by_architecture": _aggregate(rows, "architecture"),
        "by_budget_regime": _aggregate(rows, "budget_regime"),
        "by_stress": _aggregate(rows, "stress"),
        "long_horizon_by_architecture": _aggregate(long_rows, "architecture")
        if long_rows
        else [],
        "token_step_curves": _token_step_curves(rows),
    }


@app.delete("/api/experiment-group/{base}")
def reset_experiment_group(base: str) -> dict[str, Any]:
    """Delete every per-architecture run in a playground experiment group."""
    import shutil

    if not base.startswith("playground_") or "/" in base or ".." in base:
        raise HTTPException(status_code=400, detail="Invalid experiment base")
    members = _group_members(base)
    if not members:
        raise HTTPException(status_code=404, detail=f"No experiment group: {base}")
    for member in members:
        shutil.rmtree(OUTPUTS_DIR / member)
    return {"reset": base, "removed": members}


class ForexSuiteRequest(BaseModel):
    architecture: str = "baham"
    budget_regime: str = "balanced"
    model: str | None = None
    orchestrator: str = "langgraph"
    experiment: str | None = SUITE_TASK_ID
    record: bool = True


def _failed_suite_result(
    task: Any,
    *,
    architecture: str,
    budget_regime: str,
    message: str,
) -> Any:
    from baham.agents.forex import ForexAgentResult

    return ForexAgentResult(
        agent_type="forex",
        goal=task.goal,
        architecture=architecture,
        budget_regime=budget_regime,
        success=False,
        final_answer=message,
        steps=0,
        token_cost=0,
        task_id=task.task_id,
        score=0.0,
        checks_passed=0,
        checks_total=len(task.success_checks or []),
        delayed_recall_success=0.0,
        early_checks=list(task.early_checks or []),
        error=message,
    )


def _suite_payload(
    summary: Any,
    *,
    architecture: str,
    budget_regime: str,
    model: str | None,
    orchestrator: str,
    recording: dict[str, Any],
) -> dict[str, Any]:
    from dataclasses import asdict

    protocol = protocol_card(model=model)
    lines = [
        (
            f"{item.tag} {item.task_id}: "
            f"{'SUCCESS' if item.success else 'FAILED'} "
            f"(recall {item.delayed_recall_success:.2f}, "
            f"{item.steps} steps, {item.token_cost} tokens)"
        )
        for item in summary.tasks
    ]
    return {
        "agent_type": "forex",
        "run_id": SUITE_TASK_ID,
        "goal": "Run T1 through T18 and score the catalog as one run.",
        "architecture_key": architecture,
        "architecture": ARCHITECTURE_LABELS.get(architecture, architecture),
        "budget_regime": budget_regime,
        "success": summary.success,
        "final_answer": "\n".join(lines),
        "steps": summary.steps,
        "token_cost": summary.token_cost,
        "model": protocol["model"],
        "temperature": protocol["temperature"],
        "tokenizer": protocol["tokenizer"],
        "token_cost_source": protocol.get("token_cost_rule", ""),
        "long_horizon": {
            "horizon_steps": summary.steps,
            "max_steps": summary.max_steps,
            "horizon_utilization": summary.horizon_utilization,
            "completed_via_finish": summary.completed_via_finish,
            "tool_calls": summary.tool_calls,
            "parse_errors": 0,
            "retrieval_calls": summary.retrieval_calls,
            "unique_memory_items_retrieved": summary.unique_memory_items,
            "mean_retrieved_per_step": round(
                summary.retrieval_calls / max(1, summary.steps), 4
            ),
            "memory_reuse_ratio": summary.mean_memory_reuse,
            "mean_tokens_per_step": summary.mean_tokens_per_step,
            "cost_normalized_success": summary.cost_normalized_success,
        },
        "logs": [],
        "extra": {
            "orchestrator": orchestrator,
            "suite": True,
            "task_id": SUITE_TASK_ID,
            "task_count": summary.task_count,
            "tasks_succeeded": summary.tasks_succeeded,
            "mean_success": summary.mean_success,
            "mean_score": summary.mean_score,
            "score": summary.mean_score,
            "checks_passed": summary.checks_passed,
            "checks_total": summary.checks_total,
            "delayed_recall_success": summary.mean_delayed_recall,
            "mean_delayed_recall": summary.mean_delayed_recall,
            "suite_tasks": [asdict(item) for item in summary.tasks],
            "allow_orders": False,
            "max_units": 1,
            "long_horizon": True,
            "forex_broker": "mt5",
            **protocol,
            **recording,
        },
    }


@app.post("/api/forex-suite")
def run_forex_suite(req: ForexSuiteRequest) -> StreamingResponse:
    """Run T1–T18 under one architecture and record one metric row."""
    from pydantic import ValidationError

    try:
        validated = AgentRunRequest(
            agent_type="forex",
            goal="Run T1 through T18 and score the catalog as one run.",
            architecture=req.architecture,
            budget_regime=req.budget_regime,
            model=req.model,
            orchestrator=req.orchestrator,
            experiment=req.experiment or SUITE_TASK_ID,
            record=req.record,
            task_id=SUITE_TASK_ID,
            long_horizon=True,
            allow_orders=False,
            max_units=1,
            max_steps=40,
        )
    except ValidationError as exc:
        messages = [str(err.get("msg", err)) for err in exc.errors()]
        raise HTTPException(status_code=422, detail="; ".join(messages)) from exc

    tasks = load_forex_tasks(LONG_HORIZON_FOREX_TASKS)
    if len(tasks) != 18:
        raise HTTPException(
            status_code=500,
            detail=f"Expected 18 portfolio tasks, found {len(tasks)}",
        )

    # Experiment-wide .env constants apply to every architecture: horizon
    # enforcement (BAHAM_ENFORCE_HORIZON) and sampling temperature
    # (AGENT_TEMPERATURE, read inside the agent loop).
    from baham.config import enforce_horizon as cfg_enforce_horizon

    horizon_enforced = cfg_enforce_horizon()

    def generate():
        import json as _json

        items: list[tuple[Any, Any]] = []
        yield _json.dumps({"event": "start", "task_count": len(tasks)}) + "\n"
        for index, task in enumerate(tasks, start=1):
            yield (
                _json.dumps(
                    {
                        "event": "task",
                        "status": "running",
                        "index": index,
                        "task_count": len(tasks),
                        "task_id": task.task_id,
                        "tag": (task.portfolio_task_tags or [task.task_id])[0],
                    }
                )
                + "\n"
            )
            try:
                result = run_forex_task(
                    task,
                    architecture=validated.architecture,
                    budget_regime=validated.budget_regime,
                    model=validated.model or agent_model(),
                    orchestrator=validated.orchestrator,
                    horizon_floor=(
                        int(task.memory_required_at or 0) if horizon_enforced else 0
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - keep the suite as one run
                result = _failed_suite_result(
                    task,
                    architecture=validated.architecture,
                    budget_regime=validated.budget_regime,
                    message=str(exc),
                )
            items.append((task, result))
            yield (
                _json.dumps(
                    {
                        "event": "task",
                        "status": "done",
                        "index": index,
                        "task_count": len(tasks),
                        "task_id": task.task_id,
                        "tag": (task.portfolio_task_tags or [task.task_id])[0],
                        "success": bool(result.success),
                        "steps": int(result.steps or 0),
                        "token_cost": int(result.token_cost or 0),
                    }
                )
                + "\n"
            )
        summary = summarize_forex_suite(items)
        recording: dict[str, Any] = {"recorded": False}
        if validated.record:
            try:
                row = forex_suite_eval_row(
                    summary,
                    architecture=validated.architecture,
                    budget_regime=validated.budget_regime,
                )
                base = _experiment_run_name(validated.experiment, "forex")
                run_name = _experiment_arch_run_name(base, validated.architecture)
                row_count = _append_experiment_row(
                    run_name,
                    row,
                    base=base,
                    architecture=validated.architecture,
                    agent_type="forex",
                    replace=True,
                )
                recording = {
                    "recorded": True,
                    "experiment": run_name,
                    "experiment_base": base,
                    "experiment_name": _experiment_short_name(base),
                    "architecture": validated.architecture,
                    "architecture_label": ARCHITECTURE_LABELS.get(
                        validated.architecture, validated.architecture
                    ),
                    "agent_type": "forex",
                    "agent_label": AGENT_LABELS.get("forex", "forex"),
                    "experiment_rows": row_count,
                }
            except Exception as exc:  # noqa: BLE001 - still return the suite metrics
                recording = {"recorded": False, "recording_error": str(exc)}
        payload = _suite_payload(
            summary,
            architecture=validated.architecture,
            budget_regime=validated.budget_regime,
            model=validated.model,
            orchestrator=validated.orchestrator,
            recording=recording,
        )
        _persist_agent_run(payload)
        yield _json.dumps({"event": "result", "result": payload}) + "\n"

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/agent/run")
def run_agent(req: AgentRunRequest) -> dict[str, Any]:
    architecture = Architecture(req.architecture)
    budget_regime = BudgetRegime(req.budget_regime)
    try:
        if req.agent_type == "coding":
            workspace: Path | None = None
            build_info: dict[str, Any] = {}
            if req.allow_write:
                # App-building runs must never mutate the project repo. Build in
                # an isolated, writable workspace under outputs/ (mounted volume)
                # seeded from the chosen scaffold template.
                from baham.agents.build_workspace import prepare_build_workspace
                from baham.agents.coding import CodingTask

                template = req.build_template or DEFAULT_BUILD_TEMPLATE
                app_slug = _slugify(req.app_name or "app")
                build_task = CodingTask(
                    task_id=app_slug,
                    goal=req.goal,
                    success_checks=[],
                    build_template=template,
                    allow_write=True,
                )
                workspace = prepare_build_workspace(build_task, PLAYGROUND_BUILDS_DIR)
                build_info = {
                    "workspace": str(workspace),
                    "build_template": template,
                    "app_name": app_slug,
                }
            success_checks = [c for c in (req.success_checks or []) if c.strip()]
            result = run_coding_agent(
                goal=req.goal,
                task_id=_slugify(req.app_name or req.goal[:40]),
                success_checks=success_checks or None,
                architecture=architecture,
                budget_regime=budget_regime,
                model=req.model or agent_model(),
                max_steps=req.max_steps,
                allow_write=req.allow_write,
                verify_tests=req.verify_tests,
                orchestrator=req.orchestrator,
                workspace=workspace,
            )
            extra: dict[str, Any] = {
                "score": result.score,
                "checks_passed": result.checks_passed,
                "checks_total": result.checks_total,
                "tests_passed": result.tests_passed,
                "files_changed": result.files_changed,
                **build_info,
            }
            extra.update(
                _safe_record_experiment(
                    req, result, "coding", workspace, success_checks
                )
            )
            response = _serialize_agent_result(
                result,
                "coding",
                max_steps=req.max_steps,
                orchestrator=req.orchestrator,
                extra=extra,
            )
            return _persist_agent_run(response)
        elif req.agent_type == "forex":
            success_checks = [c for c in (req.success_checks or []) if c.strip()]
            goal_l = req.goal.lower()
            analysis_only_no_order = not req.allow_orders and (
                "place_orders=false" in goal_l
                or "without placing or simulating orders" in goal_l
                or ("without placing" in goal_l and "orders" in goal_l)
            )
            early_checks = [c for c in (req.early_checks or []) if c.strip()]
            if analysis_only_no_order:
                # The UI can retain checks from an order-enabled/account-baseline
                # task while the goal explicitly asks for one analysis-only tool
                # call. Keep evidence checks that can exist in the final report
                # and drop impossible order/account-state checks so correct
                # no-order APC/fixed-rag runs are not marked failed.
                impossible_success = {
                    "selected",
                    "order",
                    "open trade",
                    "open trades",
                }
                success_checks = [
                    c
                    for c in success_checks
                    if c.strip().lower() not in impossible_success
                ]
                if not any(
                    token in goal_l
                    for token in ("account_summary", "balance", "currency")
                ):
                    early_checks = []
            result = run_forex_agent(
                goal=req.goal,
                task_id=req.task_id or "",
                success_checks=success_checks or None,
                early_checks=early_checks or None,
                architecture=architecture,
                budget_regime=budget_regime,
                model=req.model or agent_model(),
                max_steps=req.max_steps,
                allow_orders=req.allow_orders,
                max_units=req.max_units,
                long_horizon=req.long_horizon,
                orchestrator=req.orchestrator,
            )
            forex_extra: dict[str, Any] = {
                "allow_orders": req.allow_orders,
                "max_units": req.max_units,
                "long_horizon": req.long_horizon,
                "task_id": req.task_id or result.task_id,
                "score": result.score,
                "checks_passed": result.checks_passed,
                "checks_total": result.checks_total,
                "delayed_recall_success": result.delayed_recall_success,
                "early_checks": result.early_checks,
                "forex_broker": "mt5",
            }
            forex_extra.update(
                _safe_record_experiment(
                    req,
                    result,
                    "forex",
                    None,
                    success_checks,
                    recall_checks=early_checks or None,
                )
            )
            response = _serialize_agent_result(
                result,
                "forex",
                max_steps=req.max_steps,
                orchestrator=req.orchestrator,
                extra=forex_extra,
            )
            return _persist_agent_run(response)
        else:
            raise HTTPException(
                status_code=400,
                detail="Invalid agent_type. Must be 'coding' or 'forex'",
            )
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Agent execution failed: {e}"
        ) from e


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def frontend(full_path: str) -> FileResponse:
        index = FRONTEND_DIST / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="Frontend not built")
        return FileResponse(index)
