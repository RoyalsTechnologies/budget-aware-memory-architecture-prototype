from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from baham.evaluation import run_experiment
from baham.models import Architecture
from baham.agents.coding_agent import run_coding_agent
from baham.agents.forex import run_forex_agent

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

ARCHITECTURE_LABELS = {
    "hiagent": "HiAgent",
    "agentic_plan_caching": "Agentic Plan Caching",
    "baham": "BA-HAM",
    "HiAgent": "HiAgent",
    "Agentic Plan Caching": "Agentic Plan Caching",
    "BA-HAM": "BA-HAM",
}
BENCHMARK_ARCHITECTURES = set(ARCHITECTURE_LABELS)

REPRODUCIBLE_ARCHITECTURES = {
    "hiagent": Architecture.HIAGENT,
    "agentic_plan_caching": Architecture.AGENTIC_PLAN_CACHING,
    "baham": Architecture.BAHAM,
}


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
            if data.get("kind") == "real_world_empirical":
                return "real_world_empirical"
        except json.JSONDecodeError:
            pass
    if run.startswith("empirical_"):
        return "real_world_empirical"
    return "synthetic_pilot"


def _load_rows(run: str) -> list[dict[str, Any]]:
    path = _safe_run_dir(run) / "summary.csv"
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
            try:
                row[key] = float(value) if "." in value else int(value)
            except (TypeError, ValueError):
                pass
    return rows


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _benchmark_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    benchmark_rows = []
    for row in rows:
        architecture = str(row.get("architecture", ""))
        if architecture not in BENCHMARK_ARCHITECTURES:
            continue
        labeled = dict(row)
        labeled["architecture_key"] = architecture
        labeled["architecture"] = ARCHITECTURE_LABELS[architecture]
        benchmark_rows.append(labeled)
    return benchmark_rows


def _aggregate(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(row)
    out = []
    for key, group in grouped.items():
        out.append(
            {
                group_key: key,
                "runs": len(group),
                "mean_success": _mean([float(r["success"]) for r in group]),
                "mean_delayed_recall_success": _mean(
                    [float(r["delayed_recall_success"]) for r in group]
                ),
                "mean_cost": _mean([float(r["token_cost"]) for r in group]),
                "mean_robustness": _mean([float(r["robustness"]) for r in group]),
                "mean_cost_normalized_success": _mean(
                    [float(r["cost_normalized_success"]) for r in group]
                ),
                "mean_horizon_steps": _mean([float(r["horizon_steps"]) for r in group]),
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
    rows = _benchmark_rows(_load_rows(run))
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
            "mean_delayed_recall_success": _mean(
                [float(r["delayed_recall_success"]) for r in rows]
            ),
        },
        "by_architecture": _aggregate(rows, "architecture"),
        "by_budget_regime": _aggregate(rows, "budget_regime"),
        "by_stress": _aggregate(rows, "stress"),
        "long_horizon_by_architecture": _aggregate(long_rows, "architecture")
        if long_rows
        else [],
    }


@app.post("/api/reproduce/{architecture}")
def reproduce_architecture(
    architecture: str, seeds: int = Query(1, ge=1, le=10)
) -> dict[str, Any]:
    if architecture not in REPRODUCIBLE_ARCHITECTURES:
        raise HTTPException(
            status_code=400,
            detail="Architecture must be hiagent, agentic_plan_caching, or baham",
        )
    run_name = f"reproduce_{architecture}_seed{seeds}"
    out_dir = OUTPUTS_DIR / run_name
    results = run_experiment(
        out_dir, seeds=seeds, architectures=[REPRODUCIBLE_ARCHITECTURES[architecture]]
    )
    return {
        "run": run_name,
        "architecture": ARCHITECTURE_LABELS[architecture],
        "rows": len(results),
        "summary": results
        and {
            "mean_success": round(sum(r.success for r in results) / len(results), 6),
            "mean_cost": round(sum(r.token_cost for r in results) / len(results), 6),
            "mean_delayed_recall_success": round(
                sum(r.delayed_recall_success for r in results) / len(results), 6
            ),
            "mean_cost_normalized_success": round(
                sum(r.cost_normalized_success for r in results) / len(results), 8
            ),
        },
    }


@app.post("/api/compare")
def compare_architectures(
    architectures: str = Query(...), seeds: int = Query(1, ge=1, le=10)
) -> dict[str, Any]:
    requested = [a.strip() for a in architectures.split(",") if a.strip()]
    if not requested:
        raise HTTPException(status_code=400, detail="Select at least one architecture")
    invalid = [a for a in requested if a not in REPRODUCIBLE_ARCHITECTURES]
    if invalid:
        raise HTTPException(
            status_code=400, detail=f"Invalid architectures: {', '.join(invalid)}"
        )
    # Preserve user-selected order while removing duplicates.
    ordered = list(dict.fromkeys(requested))
    run_name = f"compare_{'_vs_'.join(ordered)}_seed{seeds}"
    out_dir = OUTPUTS_DIR / run_name
    results = run_experiment(
        out_dir,
        seeds=seeds,
        architectures=[REPRODUCIBLE_ARCHITECTURES[a] for a in ordered],
    )
    return {
        "run": run_name,
        "architectures": [ARCHITECTURE_LABELS[a] for a in ordered],
        "rows": len(results),
        "summary": {
            "mean_success": round(sum(r.success for r in results) / len(results), 6),
            "mean_cost": round(sum(r.token_cost for r in results) / len(results), 6),
            "mean_delayed_recall_success": round(
                sum(r.delayed_recall_success for r in results) / len(results), 6
            ),
            "mean_cost_normalized_success": round(
                sum(r.cost_normalized_success for r in results) / len(results), 8
            ),
        },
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
        "baham", description="baham, hiagent, or agentic_plan_caching"
    )
    budget_regime: str = Field("balanced", description="strict, balanced, or generous")
    model: str | None = Field(None, description="LLM model name")
    max_steps: int = Field(10, description="Max steps for the agent run")
    allow_write: bool = Field(False, description="Allow file writes for coding agent")
    verify_tests: bool = Field(False, description="Verify tests for coding agent")
    allow_orders: bool = Field(False, description="Allow live orders for forex agent")
    max_units: int = Field(1000, description="Max units per order for forex agent")


@app.post("/api/agent/run")
def run_agent(req: AgentRunRequest) -> dict[str, Any]:
    try:
        if req.agent_type == "coding":
            result = run_coding_agent(
                goal=req.goal,
                architecture=req.architecture,
                budget_regime=req.budget_regime,
                model=req.model,
                max_steps=req.max_steps,
                allow_write=req.allow_write,
                verify_tests=req.verify_tests,
            )
            return {
                "agent_type": "coding",
                "goal": result.goal,
                "architecture": result.architecture,
                "budget_regime": result.budget_regime,
                "success": result.success,
                "final_answer": result.final_answer,
                "steps": result.steps,
                "token_cost": result.token_cost,
                "logs": [log.__dict__ for log in result.logs],
                "extra": {
                    "score": result.score,
                    "checks_passed": result.checks_passed,
                    "checks_total": result.checks_total,
                    "tests_passed": result.tests_passed,
                    "files_changed": result.files_changed,
                },
            }
        elif req.agent_type == "forex":
            result = run_forex_agent(
                goal=req.goal,
                architecture=req.architecture,
                budget_regime=req.budget_regime,
                model=req.model,
                max_steps=req.max_steps,
                allow_orders=req.allow_orders,
                max_units=req.max_units,
            )
            return {
                "agent_type": "forex",
                "goal": result.goal,
                "architecture": result.architecture,
                "budget_regime": result.budget_regime,
                "success": result.success,
                "final_answer": result.final_answer,
                "steps": result.steps,
                "token_cost": result.token_cost,
                "logs": [log.__dict__ for log in result.logs],
                "extra": {
                    "allow_orders": req.allow_orders,
                    "max_units": req.max_units,
                },
            }
        else:
            raise HTTPException(
                status_code=400,
                detail="Invalid agent_type. Must be 'coding' or 'forex'",
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def frontend(full_path: str) -> FileResponse:
        index = FRONTEND_DIST / "index.html"
        if not index.exists():
            raise HTTPException(status_code=404, detail="Frontend not built")
        return FileResponse(index)
