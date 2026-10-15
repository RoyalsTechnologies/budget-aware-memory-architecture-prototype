from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .agents.build_workspace import prepare_build_workspace, scan_workspace_text
from .agents.coding import load_coding_tasks
from .agents.coding_agent import run_coding_task
from .config import agent_model
from .costing import annotate_token_step_split, mean_tokens_per_step
from .experiment_protocol import evaluation_manifest, write_manifest
from .models import Architecture, BudgetRegime
from .recall_scoring import bind_checks_to_observations as _bind_checks
from .recall_scoring import early_recall_score as _early_recall_score
from .recall_scoring import normalize_recall_text as _normalize_recall_text

BENCHMARK_ARCHITECTURES = (
    Architecture.FIXED_RAG,
    Architecture.HIAGENT,
    Architecture.AGENTIC_PLAN_CACHING,
    Architecture.BAHAM,
)

# Comparison set for runs after the 2026-10-15 fidelity audit: BA-HAM against
# the paper-faithful versions of the thesis's three baselines
# (docs/BASELINES_PAPER_FAITHFUL_SPEC.md). BENCHMARK_ARCHITECTURES above is the
# legacy set that produced the results reported to date. Adaptive-RAG is
# implemented and tested but is not part of this comparison set.
PAPER_COMPARISON_ARCHITECTURES = (
    Architecture.BUDGETED_RETRIEVAL,
    Architecture.HIAGENT_PAPER,
    Architecture.APC_PAPER,
    Architecture.BAHAM,
)


@dataclass
class CodingEvalRow:
    task_id: str
    architecture: str
    budget_regime: str
    stress: str
    seed: int
    variant_id: str
    horizon_steps: int
    delayed_recall_gap: int
    delayed_recall_success: float
    success: float
    token_cost: int
    retrieval_calls: int
    latency_ms: float
    retrieval_precision: float
    useful_memory_ratio: float
    redundant_context_ratio: float
    plan_consistency: float
    robustness: float
    cost_normalized_success: float
    score: float
    checks_passed: int
    checks_total: int
    tests_passed: bool | None
    horizon_utilization: float
    delayed_recall_measured: int = 1
    # Per-step LLM token costs (not cumulative); used by the Results chart.
    step_token_costs: list[int] | None = None
    mean_tokens_per_step: float = 0.0
    shared_horizon_steps: int | None = None
    tokens_at_shared_horizon: int | None = None
    tail_tokens: int | None = None
    extra_steps: int | None = None
    # Non-empty when the run aborted (e.g. upstream API failure after retries).
    # Analysis applies the pre-registered exclusion rule to such rows instead of
    # silently scoring them as quality failures.
    error: str = ""


def step_token_costs_from_logs(logs: list[Any]) -> list[int]:
    """Extract per-step token costs from agent step logs."""
    costs: list[int] = []
    for log in logs:
        if hasattr(log, "token_cost"):
            value = log.token_cost
        elif isinstance(log, dict):
            value = log.get("token_cost", 0)
        else:
            value = 0
        try:
            costs.append(max(0, int(value or 0)))
        except (TypeError, ValueError):
            costs.append(0)
    return costs


def result_to_eval_row(
    result,
    *,
    task_id: str,
    architecture: str,
    budget_regime: str,
    max_steps: int,
    delayed_recall_success: float | None = None,
    stress: str = "clean",
    seed: int = 0,
) -> CodingEvalRow:
    """Build a dashboard-compatible eval row from a single coding agent result.

    ``delayed_recall_success`` is optional: when ``None`` the metric is not
    measured (no early-recall checks were provided), and the row is flagged with
    ``delayed_recall_measured=0`` so the dashboard can omit it.

    Coding-specific fields (``score``, ``checks_passed``, ``checks_total``,
    ``tests_passed``) are read via ``getattr`` so this works for any
    ``AgentRunResult`` (e.g. the forex agent), which lacks them.
    """
    retrieval_calls, memory_reuse = _retrieval_stats(result.logs)
    success_value = 1.0 if result.success else 0.0
    horizon_utilization = round(result.steps / max_steps, 4) if max_steps else 0.0
    measured = delayed_recall_success is not None
    dr = round(delayed_recall_success, 4) if measured else 0.0
    # Per-row robustness is stored as success under the row's condition. True
    # robustness R_p = S_p / S_0 is computed during aggregation when
    # clean and perturbed/stress rows are available.
    robustness = round(success_value, 4)
    step_costs = step_token_costs_from_logs(result.logs)
    return CodingEvalRow(
        task_id=task_id,
        architecture=architecture,
        budget_regime=budget_regime,
        stress=stress,
        seed=seed,
        variant_id="base",
        horizon_steps=result.steps,
        delayed_recall_gap=max(0, max_steps - 1),
        delayed_recall_success=dr,
        success=success_value,
        token_cost=result.token_cost,
        retrieval_calls=retrieval_calls,
        latency_ms=round(sum(log.latency_ms for log in result.logs), 4),
        retrieval_precision=round(memory_reuse, 4),
        useful_memory_ratio=round(memory_reuse, 4),
        redundant_context_ratio=round(1 - memory_reuse, 4),
        plan_consistency=1.0,
        robustness=robustness,
        cost_normalized_success=round(success_value / max(1, result.token_cost), 8),
        score=getattr(result, "score", success_value),
        checks_passed=getattr(result, "checks_passed", 0),
        checks_total=getattr(result, "checks_total", 0),
        tests_passed=getattr(result, "tests_passed", None),
        horizon_utilization=horizon_utilization,
        delayed_recall_measured=1 if measured else 0,
        step_token_costs=step_costs or None,
        mean_tokens_per_step=mean_tokens_per_step(result.token_cost, result.steps),
    )


def _log_action(log: Any) -> str:
    if hasattr(log, "action"):
        return str(log.action or "")
    if isinstance(log, dict):
        return str(log.get("action") or "")
    return ""


def _log_observation(log: Any) -> str:
    if hasattr(log, "observation"):
        value = log.observation
    elif isinstance(log, dict):
        value = log.get("observation")
    else:
        value = ""
    return str(value or "")


def infer_early_recall_checks(logs: list[Any], goal: str = "") -> list[str]:
    """Derive delayed-recall substring checks from early tool observations.

    Checks are goal-scoped so a wandering agent (e.g. account goal that later
    calls ``get_rsi``) does not invent extra required facts like ``EUR_USD``.
    """
    import re

    tool_logs = [
        log
        for log in logs
        if _log_action(log) not in {"finish", "parse_error"}
        and (_log_observation(log) or "").strip()
        and not (_log_observation(log) or "")
        .strip()
        .startswith(("Tool error", "Unknown tool"))
    ]
    if not tool_logs:
        return []

    goal_l = goal.lower()
    goal_pairs = re.findall(r"[A-Z]{3}_[A-Z]{3}", goal)
    account_goal = any(
        key in goal_l for key in ("account summary", "account", "balance", "open trade")
    )
    # Do not treat "open trade count" as a market/trading goal.
    market_goal = bool(goal_pairs) or any(
        key in goal_l
        for key in ("rsi", "price", "pair", "place order", "market order", "analyze")
    )
    # Pure account-summary goals: only facts from account_summary.
    if account_goal and not market_goal:
        early = [log for log in tool_logs if _log_action(log) == "account_summary"][
            :1
        ] or tool_logs[:1]
    else:
        early_count = max(1, min(len(tool_logs), max(2, len(tool_logs) // 2)))
        early = tool_logs[:early_count]

    checks: list[str] = []
    for log in early:
        obs = _log_observation(log)
        action = _log_action(log)
        if not (account_goal and not market_goal):
            checks.extend(re.findall(r"[A-Z]{3}_[A-Z]{3}", obs))
        # Prefer quoted string balances; also accept bare JSON numbers.
        for match in re.findall(r'"balance"\s*:\s*"([^"]+)"', obs):
            # Canonical numeric form so later "$99,998.63" answers still match.
            checks.append(_normalize_recall_text(match).strip() or match)
        for match in re.findall(r'"balance"\s*:\s*([0-9]+(?:\.[0-9]+)?)', obs):
            checks.append(_normalize_recall_text(match).strip() or match)
        if action == "account_summary" or (account_goal and not market_goal):
            for match in re.findall(r'"openTradeCount"\s*:\s*(\d+)', obs):
                # Keep distinctive enough: require the phrase in the answer via
                # a composite check handled in scoring for short digits.
                if len(match) >= 3:
                    checks.append(match)
        # Skip bare currency codes (USD/EUR/...) — too weak for delayed recall.
        if market_goal or not account_goal:
            for match in re.findall(r"RSI[=:\s]+([\d.]+)", obs, flags=re.IGNORECASE):
                checks.append(match)
            for match in re.findall(r'"rsi"\s*:\s*([0-9]+(?:\.[0-9]+)?)', obs):
                checks.append(match)
        for match in re.findall(r"[\w./-]+\.(?:py|js|jsx|json|md|txt)", obs):
            if "/" in match or match.startswith(
                ("app/", "src/", "backend/", "frontend/")
            ):
                checks.append(match)

    if not checks and goal.strip():
        for token in re.findall(r"[A-Z]{3}_[A-Z]{3}", goal):
            checks.append(token)
        for word in re.findall(r"\b[\w./-]{5,}\b", goal):
            if any(ch in word for ch in ("/", ".", "_")):
                checks.append(word)

    deduped: list[str] = []
    seen: set[str] = set()
    for check in checks:
        key = check.lower()
        if len(check) < 3 or key in seen:
            continue
        seen.add(key)
        deduped.append(check)
        if len(deduped) >= 5:
            break
    return deduped


def measure_agent_delayed_recall(
    *,
    logs: list[Any],
    final_answer: str,
    workspace_text: str = "",
    goal: str = "",
    success_checks: list[str] | None = None,
) -> tuple[float | None, list[str]]:
    """Score delayed recall for a live agent run.

    Uses explicit ``success_checks`` when provided; otherwise infers early-step
    facts from tool observations so forex and coding playground runs still get
    a delayed-recall metric on the Results tab.
    """
    checks = [check.strip() for check in (success_checks or []) if check.strip()]
    if not checks:
        checks = infer_early_recall_checks(logs, goal)
    if not checks:
        return None, []
    bound = _bind_checks(checks, logs)
    score = _early_recall_score(final_answer, workspace_text, checks, logs=logs)
    return score, bound


def _retrieval_stats(logs: list) -> tuple[int, float]:
    retrieved_per_step = [len(log.retrieved_ids) for log in logs]
    total = sum(retrieved_per_step)
    unique_ids: set[str] = set()
    for log in logs:
        unique_ids.update(log.retrieved_ids)
    reuse = 1 - (len(unique_ids) / total) if total else 0.0
    return total, reuse


def run_coding_evaluation(
    tasks_path: Path,
    out_dir: Path,
    *,
    architectures: list[Architecture] | None = None,
    budget_regimes: list[BudgetRegime] | None = None,
    model: str | None = None,
    limit: int | None = None,
    workspaces_dir: Path | None = None,
    seeds: list[int] | None = None,
) -> list[CodingEvalRow]:
    """Run long-horizon app-building tasks across memory architectures.

    ``seeds`` are repeat-run identifiers. Live LLM calls are not perfectly
    deterministic, so repeated seeds make variance explicit in the output matrix
    and keep workspace/log directories isolated for each repetition.
    """
    tasks = load_coding_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"No coding tasks found in {tasks_path}")

    archs = list(architectures or BENCHMARK_ARCHITECTURES)
    regimes = list(budget_regimes or list(BudgetRegime))
    seed_list = list(seeds) if seeds else [0]
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_root = (workspaces_dir or out_dir / "workspaces").resolve()
    ws_root.mkdir(parents=True, exist_ok=True)

    rows: list[CodingEvalRow] = []
    resolved_model = model or agent_model()
    write_manifest(
        out_dir / "manifest.json",
        evaluation_manifest(
            kind="long_horizon_coding_eval",
            model=resolved_model,
            seeds=seed_list,
            prompt_template="coding_system_prompt",
            extra={
                "tasks_file": str(tasks_path),
                "architectures": [a.value for a in archs],
                "budget_regimes": [r.value for r in regimes],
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
            for regime in regimes:
                for arch in archs:
                    workspace = prepare_build_workspace(
                        task,
                        ws_root
                        / f"seed{seed}"
                        / arch.value
                        / regime.value
                        / task.task_id,
                    )
                    result = run_coding_task(
                        task,
                        workspace=workspace,
                        architecture=arch,
                        budget_regime=regime,
                        model=resolved_model,
                        out_dir=out_dir
                        / "runs"
                        / f"seed{seed}"
                        / arch.value
                        / regime.value,
                    )
                    workspace_text = scan_workspace_text(workspace)
                    delayed_recall = _early_recall_score(
                        result.final_answer,
                        workspace_text,
                        task.early_checks,
                        logs=result.logs,
                    )
                    retrieval_calls, memory_reuse = _retrieval_stats(result.logs)
                    success_value = 1.0 if result.success else 0.0
                    horizon_utilization = (
                        round(result.steps / task.max_steps, 4)
                        if task.max_steps
                        else 0.0
                    )
                    step_costs = step_token_costs_from_logs(result.logs)
                    row = CodingEvalRow(
                        task_id=task.task_id,
                        architecture=arch.value,
                        budget_regime=regime.value,
                        stress="clean",
                        seed=seed,
                        variant_id="base",
                        horizon_steps=result.steps,
                        delayed_recall_gap=max(0, task.max_steps - 1),
                        delayed_recall_success=round(delayed_recall, 4),
                        success=success_value,
                        token_cost=result.token_cost,
                        retrieval_calls=retrieval_calls,
                        latency_ms=round(sum(log.latency_ms for log in result.logs), 4),
                        retrieval_precision=round(memory_reuse, 4),
                        useful_memory_ratio=round(memory_reuse, 4),
                        redundant_context_ratio=round(1 - memory_reuse, 4),
                        plan_consistency=1.0,
                        # Store condition success here; aggregate_by_architecture
                        # converts clean/stress groups into robustness R_p = S_p/S_0.
                        robustness=round(success_value, 4),
                        cost_normalized_success=round(
                            success_value / max(1, result.token_cost), 8
                        ),
                        score=result.score,
                        checks_passed=result.checks_passed,
                        checks_total=result.checks_total,
                        tests_passed=result.tests_passed,
                        horizon_utilization=horizon_utilization,
                        step_token_costs=step_costs or None,
                        mean_tokens_per_step=mean_tokens_per_step(
                            result.token_cost, result.steps
                        ),
                    )
                    rows.append(row)
                    rows = annotate_token_step_split(rows)
                    _write_outputs(out_dir, rows)

    return rows


def _write_outputs(out_dir: Path, rows: list[CodingEvalRow]) -> None:
    payload = [asdict(row) for row in rows]
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _ci95(values: list[float]) -> float:
    """Normal-approximation half-width; useful once seeds/tasks > 1."""
    if len(values) < 2:
        return 0.0
    return 1.96 * _sample_std(values) / math.sqrt(len(values))


def aggregate_by_architecture(rows: list[CodingEvalRow]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[CodingEvalRow]] = {}
    for row in rows:
        grouped.setdefault(row.architecture, []).append(row)
    agg: dict[str, dict[str, float]] = {}
    for arch, group in grouped.items():
        costs = [float(r.token_cost) for r in group]
        success = [float(r.success) for r in group]
        delayed = [float(r.delayed_recall_success) for r in group]
        cns = [float(r.cost_normalized_success) for r in group]
        clean_success = _mean([float(r.success) for r in group if r.stress == "clean"])
        stress_names = sorted({r.stress for r in group if r.stress != "clean"})
        robustness_scores = []
        success_drop = []
        if clean_success > 0:
            for stress_name in stress_names:
                stress_success = _mean(
                    [float(r.success) for r in group if r.stress == stress_name]
                )
                robustness_scores.append(stress_success / clean_success)
                success_drop.append(clean_success - stress_success)
        # Backward-compatible dashboard field. When no perturbation rows exist,
        # robustness is not separately identified, so expose clean ASR instead
        # of the old success*delayed-recall product.
        robustness = robustness_scores or success
        per_step = [
            float(
                r.mean_tokens_per_step
                if r.mean_tokens_per_step
                else mean_tokens_per_step(r.token_cost, r.horizon_steps)
            )
            for r in group
        ]
        at_h = [
            float(r.tokens_at_shared_horizon)
            for r in group
            if r.tokens_at_shared_horizon is not None
        ]
        tail = [float(r.tail_tokens) for r in group if r.tail_tokens is not None]
        extra = [float(r.extra_steps) for r in group if r.extra_steps is not None]
        shared = [
            float(r.shared_horizon_steps)
            for r in group
            if r.shared_horizon_steps is not None
        ]
        agg[arch] = {
            "n": float(len(group)),
            "task_count": float(len({r.task_id for r in group})),
            "seed_count": float(len({r.seed for r in group})),
            "mean_horizon_steps": round(
                sum(r.horizon_steps for r in group) / len(group), 4
            ),
            "mean_horizon_utilization": round(
                sum(r.horizon_utilization for r in group) / len(group), 4
            ),
            "mean_delayed_recall_gap": round(
                sum(r.delayed_recall_gap for r in group) / len(group), 4
            ),
            "mean_delayed_recall_success": round(_mean(delayed), 4),
            "ci95_delayed_recall_success": round(_ci95(delayed), 4),
            "mean_success": round(_mean(success), 4),
            "ci95_success": round(_ci95(success), 4),
            "mean_cost": round(_mean(costs), 4),
            "std_cost": round(_sample_std(costs), 4),
            "ci95_cost": round(_ci95(costs), 4),
            "mean_tokens_per_step": round(_mean(per_step), 4),
            "mean_shared_horizon_steps": round(_mean(shared), 4) if shared else 0.0,
            "mean_tokens_at_shared_horizon": round(_mean(at_h), 4) if at_h else None,
            "mean_tail_tokens": round(_mean(tail), 4) if tail else None,
            "mean_extra_steps": round(_mean(extra), 4) if extra else 0.0,
            "mean_cost_normalized_success": round(_mean(cns), 8),
            "ci95_cost_normalized_success": round(_ci95(cns), 8),
            "mean_robustness": round(_mean(robustness), 4),
            "ci95_robustness": round(_ci95(robustness), 4),
            "mean_success_drop": round(_mean(success_drop), 4)
            if success_drop
            else None,
        }
    return agg
