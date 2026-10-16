from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .agents.coding_agent import (
    run_coding_agent,
    run_coding_benchmark,
    run_coding_tasks_file,
)
from .agents.build_workspace import prepare_build_workspace
from .agents.coding import load_coding_tasks
from .agents.forex import (
    DEFAULT_LONG_HORIZON_MAX_STEPS,
    load_forex_tasks,
    run_forex_agent,
    run_forex_benchmark,
    run_forex_task,
    run_forex_tasks_file,
)
from .config import PROJECT_ROOT, agent_model
from .experiment_protocol import evaluation_manifest, write_manifest
from .empirical import run_empirical
from .coding_evaluation import aggregate_by_architecture, run_coding_evaluation
from .forex_evaluation import run_forex_evaluation
from .integrations.metatrader5 import smoke_test_json as mt5_smoke_test_json
from .models import Architecture, BudgetRegime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="baham", description="BA-HAM research prototype CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    coding_eval = sub.add_parser(
        "coding-eval",
        help="run long-horizon app-building tasks across memory architectures",
    )
    coding_eval.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_apps.jsonl"),
    )
    coding_eval.add_argument("--out", type=Path, default=Path("outputs/coding_eval"))
    coding_eval.add_argument(
        "--architecture",
        action="append",
        default=[],
        choices=[
            "fixed_rag",
            "hiagent",
            "agentic_plan_caching",
            "baham",
            "baham_utility",
        ],
        help=(
            "architecture to evaluate (repeatable; default: fixed_rag, hiagent, "
            "apc, baham)"
        ),
    )
    coding_eval.add_argument(
        "--budget-regime",
        action="append",
        default=[],
        dest="budget_regimes",
        choices=[r.value for r in BudgetRegime],
        help="budget regime to evaluate (repeatable; default: all three)",
    )
    coding_eval.add_argument("--model", default=None)
    coding_eval.add_argument("--limit", type=int, default=None)
    coding_eval.add_argument(
        "--seeds",
        default="0",
        help="comma-separated repeat-run ids (default: 0). Live LLM runs are not deterministic.",
    )
    empirical = sub.add_parser(
        "empirical-run",
        help="run real-model empirical evaluation from a JSONL task file",
    )
    empirical.add_argument(
        "--tasks", type=Path, default=Path("data/tasks/empirical_smoke.jsonl")
    )
    empirical.add_argument("--out", type=Path, default=Path("outputs/empirical_smoke"))
    empirical.add_argument("--model", default="gpt-4o-mini")
    empirical.add_argument("--budget-tokens", type=int, default=1600)
    empirical.add_argument("--limit", type=int, default=None)
    empirical.add_argument(
        "--seeds",
        default="0,1,2",
        help=(
            "comma-separated deterministic source-order variants/repeats "
            "for real-world proof runs (default: 0,1,2)"
        ),
    )
    inspect = sub.add_parser("inspect", help="print a compact ranking from summary.csv")
    inspect.add_argument("csv_path", type=Path)
    sub.add_parser("mt5-smoke", help="verify MetaTrader 5 connectivity (or mock mode)")
    coding = sub.add_parser(
        "coding-agent", help="run a real LLM coding agent with repo tools"
    )
    coding.add_argument("--goal", help="task goal for the agent")
    coding.add_argument("--task-id", help="run a predefined task from --tasks file")
    coding.add_argument(
        "--tasks", type=Path, default=Path("data/tasks/long_horizon_apps.jsonl")
    )
    coding.add_argument(
        "--success-check",
        action="append",
        default=[],
        dest="success_checks",
        help="fact that must appear in final answer",
    )
    coding.add_argument(
        "--verify-tests",
        action="store_true",
        help="require unit tests to pass for success",
    )
    coding.add_argument(
        "--allow-write",
        action="store_true",
        help="enable edit_file and write_file tools",
    )
    coding.add_argument("--workspace", type=Path, default=PROJECT_ROOT)
    coding.add_argument(
        "--architecture",
        default=Architecture.BAHAM.value,
        choices=[
            a.value
            for a in Architecture
            if a.value.startswith("baham")
            or a.value
            in {
                "fixed_rag",
                "hybrid_rag",
                "summary_only",
                "full_context",
                "no_memory",
                "hiagent",
                "agentic_plan_caching",
            }
        ],
    )
    coding.add_argument(
        "--budget-regime",
        default=BudgetRegime.BALANCED.value,
        choices=[r.value for r in BudgetRegime],
    )
    coding.add_argument("--model", default=None)
    coding.add_argument("--max-steps", type=int, default=80)
    coding.add_argument(
        "--orchestrator",
        default="langgraph",
        choices=["langgraph", "legacy"],
        help="agent loop backend (default: langgraph; requires pip install -e '.[agents]')",
    )
    coding.add_argument("--out", type=Path, default=Path("outputs/coding_agent"))
    coding_bench = sub.add_parser(
        "coding-benchmark", help="run default coding-agent goals"
    )
    coding_bench.add_argument(
        "--out", type=Path, default=Path("outputs/coding_benchmark")
    )
    coding_bench.add_argument("--architecture", default=Architecture.BAHAM.value)
    coding_bench.add_argument("--max-steps", type=int, default=80)
    coding_bench.add_argument("--model", default=None)
    coding_tasks = sub.add_parser(
        "coding-tasks", help="run coding agent tasks from a JSONL file"
    )
    coding_tasks.add_argument(
        "--tasks", type=Path, default=Path("data/tasks/long_horizon_apps.jsonl")
    )
    coding_tasks.add_argument("--out", type=Path, default=Path("outputs/coding_tasks"))
    coding_tasks.add_argument("--architecture", default=Architecture.BAHAM.value)
    coding_tasks.add_argument("--model", default=None)
    coding_tasks.add_argument("--limit", type=int, default=None)
    forex_eval = sub.add_parser(
        "forex-eval",
        help="run multi-phase forex tasks across memory architectures",
    )
    forex_eval.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_forex.jsonl"),
    )
    forex_eval.add_argument("--out", type=Path, default=Path("outputs/forex_eval"))
    forex_eval.add_argument(
        "--architecture",
        action="append",
        default=[],
        choices=[
            "fixed_rag",
            "hiagent",
            "agentic_plan_caching",
            "baham",
            "baham_utility",
            "budgeted_retrieval",
            "hiagent_paper",
            "apc_paper",
            "adaptive_rag",
        ],
        help=(
            "architecture to evaluate (repeatable; default: fixed_rag, hiagent, "
            "apc, baham)"
        ),
    )
    forex_eval.add_argument(
        "--budget-regime",
        action="append",
        default=[],
        dest="budget_regimes",
        choices=[r.value for r in BudgetRegime],
        help="budget regime to evaluate (repeatable; default: all three)",
    )
    forex_eval.add_argument("--model", default=None)
    forex_eval.add_argument("--limit", type=int, default=None)
    forex_eval.add_argument(
        "--seeds",
        default=None,
        help=(
            "comma-separated repeat-run ids; overrides the BAHAM_SEEDS .env "
            "constant for this run"
        ),
    )
    forex_eval.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="override each task's max_steps (use for a shorter defense run)",
    )
    forex_eval.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run: skip completed cells, retry errored ones",
    )
    forex_eval.add_argument(
        "--enforce-horizon",
        action="store_true",
        help=(
            "force horizon enforcement on for this run (otherwise the "
            "BAHAM_ENFORCE_HORIZON .env constant decides); refuses an early "
            "finish until each task's memory_required_at step"
        ),
    )
    publication_eval = sub.add_parser(
        "publication-eval",
        help=(
            "run the cross-domain evaluation matrix: forex plus coding tasks, "
            "with repeated seeds and aggregate statistics"
        ),
    )
    publication_eval.add_argument(
        "--forex-tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_forex.jsonl"),
    )
    publication_eval.add_argument(
        "--coding-tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_apps.jsonl"),
    )
    publication_eval.add_argument(
        "--out", type=Path, default=Path("outputs/publication_eval")
    )
    publication_eval.add_argument(
        "--architecture",
        action="append",
        default=[],
        choices=[
            "fixed_rag",
            "hiagent",
            "agentic_plan_caching",
            "baham",
            "baham_utility",
        ],
        help="architecture to evaluate (repeatable; default: thesis benchmark set)",
    )
    publication_eval.add_argument(
        "--budget-regime",
        action="append",
        default=[],
        dest="budget_regimes",
        choices=[r.value for r in BudgetRegime],
        help="budget regime to evaluate (repeatable; default: balanced)",
    )
    publication_eval.add_argument("--model", default=None)
    publication_eval.add_argument("--limit", type=int, default=None)
    publication_eval.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="comma-separated repeat-run ids (default: 0,1,2,3,4)",
    )
    publication_eval.add_argument(
        "--forex-max-steps",
        type=int,
        default=None,
        help="optional forex max-steps override for short dry runs",
    )
    forex_tasks = sub.add_parser(
        "forex-tasks",
        help="run forex agent tasks from a JSONL file",
    )
    forex_tasks.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_forex.jsonl"),
    )
    forex_tasks.add_argument("--out", type=Path, default=Path("outputs/forex_tasks"))
    forex_tasks.add_argument("--architecture", default=Architecture.BAHAM.value)
    forex_tasks.add_argument("--model", default=None)
    forex_tasks.add_argument("--limit", type=int, default=None)
    forex = sub.add_parser(
        "forex-agent",
        help="run a real LLM forex agent against MetaTrader 5",
    )
    forex.add_argument("--goal", default=None)
    forex.add_argument(
        "--task-id",
        default=None,
        help="run a task from --tasks JSONL instead of --goal",
    )
    forex.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/tasks/long_horizon_forex.jsonl"),
    )
    forex.add_argument(
        "--long-horizon",
        action="store_true",
        help="use multi-phase prompt and default step ceiling for goal-driven runs",
    )
    forex.add_argument(
        "--success-check",
        action="append",
        default=[],
        dest="success_checks",
        help="substring checks for final_answer success (repeatable)",
    )
    forex.add_argument("--architecture", default=Architecture.BAHAM.value)
    forex.add_argument(
        "--budget-regime",
        default=BudgetRegime.BALANCED.value,
        choices=[r.value for r in BudgetRegime],
    )
    forex.add_argument("--model", default=None)
    forex.add_argument("--max-steps", type=int, default=10)
    forex.add_argument(
        "--orchestrator",
        default="langgraph",
        choices=["langgraph", "legacy"],
        help="agent loop backend (default: langgraph; requires pip install -e '.[agents]')",
    )
    forex.add_argument(
        "--live-orders",
        action="store_true",
        help="allow real practice orders (default: dry-run)",
    )
    forex.add_argument("--max-units", type=int, default=1000)
    forex.add_argument("--out", type=Path, default=Path("outputs/forex_agent"))
    forex_bench = sub.add_parser(
        "forex-benchmark", help="run default forex-agent analysis goals"
    )
    forex_bench.add_argument(
        "--out", type=Path, default=Path("outputs/forex_benchmark")
    )
    forex_bench.add_argument("--architecture", default=Architecture.BAHAM.value)
    forex_bench.add_argument("--max-steps", type=int, default=8)
    forex_bench.add_argument("--live-orders", action="store_true")
    train_rl = sub.add_parser(
        "train-rl",
        help="train BA-HAM RL memory controller (imitate utility, then REINFORCE)",
    )
    train_rl.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/rl/baham_policy.json"),
        help="policy checkpoint path",
    )
    train_rl.add_argument("--n-tasks", type=int, default=24)
    train_rl.add_argument("--imitate-epochs", type=int, default=25)
    train_rl.add_argument("--rl-epochs", type=int, default=15)
    train_rl.add_argument("--episodes-per-epoch", type=int, default=16)
    train_rl.add_argument("--seed", type=int, default=0)
    train_rl.add_argument(
        "--budget-regime",
        default=BudgetRegime.BALANCED.value,
        choices=[r.value for r in BudgetRegime],
    )
    train_rl.add_argument(
        "--trajectories",
        type=Path,
        default=None,
        help="logged real-agent episodes dir/file (default: outputs/rl/trajectories if present)",
    )
    train_rl.add_argument(
        "--no-synthetic",
        action="store_true",
        help="train only from logged trajectories (no synthetic delayed-recall mix)",
    )
    train_rl.add_argument(
        "--horizons",
        default="8,12,16",
        help="synthetic episode lengths, comma-separated (e.g. 8,12,16,100)",
    )
    ablation_eval = sub.add_parser(
        "ablation-eval",
        help=(
            "matched RQ2 knockouts: baham_utility versus no-controller, "
            "no-semantic, no-plan-cache, and no-archive on the delayed-recall store"
        ),
    )
    ablation_eval.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/ablation/rq2_knockout"),
        help="directory for summary.json, rows.csv, and manifest.json",
    )
    ablation_eval.add_argument("--n-tasks", type=int, default=12)
    ablation_eval.add_argument(
        "--horizons",
        default="8,16,32",
        help="episode lengths, comma-separated",
    )
    ablation_eval.add_argument(
        "--budget-regime",
        action="append",
        default=[],
        dest="budget_regimes",
        choices=[r.value for r in BudgetRegime],
        help="budget regime to evaluate (repeatable; default: all three)",
    )
    ablation_eval.add_argument("--seed", type=int, default=0)
    ablation_eval.add_argument(
        "--held-out-offset",
        type=int,
        default=10_000,
        help="added to --seed; default matches the RQ3 held-out tasks",
    )
    swe = sub.add_parser(
        "swebench-predict",
        help="run each architecture on SWE-bench (Lite) and write official predictions",
    )
    swe.add_argument(
        "--instances",
        type=Path,
        required=True,
        help="local JSONL/JSON export of the dataset",
    )
    swe.add_argument("--out", type=Path, default=Path("outputs/swebench_lite"))
    swe.add_argument(
        "--sample", type=int, default=None, help="deterministic random subset size"
    )
    swe.add_argument("--sample-seed", type=int, default=0)
    swe.add_argument(
        "--limit", type=int, default=None, help="first N instances (prefer --sample)"
    )
    swe.add_argument(
        "--architecture",
        action="append",
        default=[],
        choices=[
            "fixed_rag",
            "hiagent",
            "agentic_plan_caching",
            "baham",
            "baham_utility",
        ],
    )
    swe.add_argument("--max-steps", type=int, default=60)
    swe.add_argument("--model", default=None)
    token_dec = sub.add_parser(
        "token-decomposition",
        help="split a live suite's token gap into step-count vs per-step-size effects",
    )
    token_dec.add_argument("--outputs", type=Path, default=Path("outputs"))
    token_dec.add_argument("--prefix", default="playground_forex_t01_t18")
    token_dec.add_argument(
        "--out", type=Path, default=Path("outputs/token_decomposition")
    )
    pareto = sub.add_parser(
        "pareto-report",
        help="quality-cost Pareto front of the store matrix with paired bootstrap CIs",
    )
    pareto.add_argument(
        "--matrix",
        type=Path,
        default=Path("outputs/publication_hybrid_external_ablations_seed10"),
    )
    pareto.add_argument("--out", type=Path, default=Path("outputs/pareto"))
    pareto.add_argument("--replicates", type=int, default=2000)
    prereg = sub.add_parser(
        "prereg-analysis",
        help="pre-registered T1_T18 analysis over one or more forex-eval arms",
    )
    prereg.add_argument(
        "--arm",
        action="append",
        required=True,
        help="NAME=DIR of a forex-eval output (repeat; two arms enable the steering test)",
    )
    prereg.add_argument(
        "--out", type=Path, default=Path("outputs/prereg_t1_t18/analysis")
    )
    prereg.add_argument("--replicates", type=int, default=2000)
    store_matrix = sub.add_parser(
        "store-matrix",
        help=(
            "deterministic RQ1 quality--cost matrix: all 11 architectures over "
            "the 18-task stress suite x seeds x 3 budget regimes (Table tab:seed10)"
        ),
    )
    store_matrix.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/publication_hybrid_external_ablations_seed10"),
        help="directory for summary.json, rows.csv, and manifest.json",
    )
    store_matrix.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="number of deterministic seed variants (default: 10)",
    )
    store_matrix.add_argument(
        "--evidence-style",
        choices=["marked", "unmarked", "heldout"],
        default="marked",
        help="unmarked removes the benchmark's evidence/noise labels (robustness check)",
    )
    store_matrix.add_argument(
        "--query-style",
        choices=["cued", "neutral", "heldout"],
        default="cued",
        help="neutral removes the controller's recall-cue words from the final query",
    )
    eval_rl = sub.add_parser(
        "eval-rl",
        help=(
            "held-out comparison of baham (learned policy) vs baham_utility "
            "on the delayed-recall store protocol"
        ),
    )
    eval_rl.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/rl/rq3_heldout"),
        help="directory for summary.json, rows.csv, and manifest.json",
    )
    eval_rl.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="policy checkpoint (default: outputs/rl/baham_policy.json if present)",
    )
    eval_rl.add_argument("--n-tasks", type=int, default=12)
    eval_rl.add_argument(
        "--horizons",
        default="8,16,32",
        help="held-out episode lengths, comma-separated",
    )
    eval_rl.add_argument(
        "--budget-regime",
        action="append",
        default=[],
        dest="budget_regimes",
        choices=[r.value for r in BudgetRegime],
        help="budget regime to evaluate (repeatable; default: all three)",
    )
    eval_rl.add_argument("--seed", type=int, default=0, help="training-seed base")
    eval_rl.add_argument(
        "--held-out-offset",
        type=int,
        default=10_000,
        help="added to --seed so eval tasks are disjoint from training",
    )
    label_offline = sub.add_parser(
        "label-offline",
        help=(
            "retroactively label outputs/agent_runs into BA-HAM RL trajectories "
            "(utility twin + optional hindsight)"
        ),
    )
    label_offline.add_argument(
        "--runs",
        type=Path,
        default=Path("outputs/agent_runs"),
        help="agent run JSON file or directory",
    )
    label_offline.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/rl/trajectories"),
        help="where to write baham_rl_episode_v1 JSON files",
    )
    label_offline.add_argument(
        "--no-hindsight",
        action="store_true",
        help="use twin labels only (disable look-ahead overrides)",
    )
    label_offline.add_argument(
        "--token-threshold",
        type=int,
        default=4000,
        help="cumulative-token pressure for hindsight archive_old",
    )
    label_offline.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "coding-eval":
        architectures = (
            [Architecture(a) for a in args.architecture] if args.architecture else None
        )
        regimes = (
            [BudgetRegime(r) for r in args.budget_regimes]
            if args.budget_regimes
            else None
        )
        seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
        rows = run_coding_evaluation(
            args.tasks,
            args.out,
            architectures=architectures,
            budget_regimes=regimes,
            model=args.model,
            limit=args.limit,
            seeds=seeds or [0],
        )
        print(json.dumps(aggregate_by_architecture(rows), indent=2))
        print(f"Wrote coding evaluation to {args.out}")
    elif args.cmd == "empirical-run":
        seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
        run_empirical(
            args.tasks,
            args.out,
            args.model,
            budget_tokens=args.budget_tokens,
            limit=args.limit,
            seeds=seeds or [0],
        )
        print(f"Wrote empirical results to {args.out}")
    elif args.cmd == "inspect":
        with args.csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: float(r["cost_normalized_success"]), reverse=True)
        for r in rows[:10]:
            print(
                f"{r['architecture']:14s} {r['budget_regime']:9s} {r['task_id']:20s} "
                f"success={r['success']} cost={r['token_cost']} "
                f"steps={r.get('horizon_steps', r.get('steps', ''))} "
                f"tps={r.get('mean_tokens_per_step', '')} "
                f"cns={r['cost_normalized_success']}"
            )
    elif args.cmd == "mt5-smoke":
        print(mt5_smoke_test_json())
    elif args.cmd == "coding-agent":
        if args.task_id:
            tasks = {t.task_id: t for t in load_coding_tasks(args.tasks)}
            if args.task_id not in tasks:
                raise SystemExit(
                    f"Unknown task_id: {args.task_id}. Available: {', '.join(tasks)}"
                )
            task = tasks[args.task_id]
            workspace = prepare_build_workspace(task, args.out / "workspace")
            result = run_coding_agent(
                task.goal,
                task_id=task.task_id,
                success_checks=task.success_checks,
                verify_tests=task.verify_tests,
                allow_write=task.allow_write,
                workspace=workspace,
                architecture=args.architecture,
                budget_regime=args.budget_regime,
                model=args.model or agent_model(),
                max_steps=task.max_steps,
                orchestrator=args.orchestrator,
                out_dir=args.out,
            )
        elif args.goal:
            result = run_coding_agent(
                args.goal,
                success_checks=args.success_checks or None,
                verify_tests=args.verify_tests,
                allow_write=args.allow_write,
                workspace=args.workspace,
                architecture=args.architecture,
                budget_regime=args.budget_regime,
                model=args.model or agent_model(),
                max_steps=args.max_steps,
                orchestrator=args.orchestrator,
                out_dir=args.out,
            )
        else:
            raise SystemExit("coding-agent requires --goal or --task-id")
        print(
            json.dumps(
                {
                    "success": result.success,
                    "score": result.score,
                    "steps": result.steps,
                    "token_cost": result.token_cost,
                    "tests_passed": result.tests_passed,
                    "final_answer": result.final_answer,
                },
                indent=2,
            )
        )
        print(f"Wrote logs to {args.out}")
    elif args.cmd == "coding-benchmark":
        results = run_coding_benchmark(
            out_dir=args.out,
            architecture=args.architecture,
            max_steps=args.max_steps,
            model=args.model,
        )
        print(
            json.dumps(
                [
                    {
                        "task_id": r.task_id,
                        "goal": r.goal,
                        "success": r.success,
                        "token_cost": r.token_cost,
                    }
                    for r in results
                ],
                indent=2,
            )
        )
        print(f"Wrote benchmark to {args.out}")
    elif args.cmd == "coding-tasks":
        results = run_coding_tasks_file(
            args.tasks,
            args.out,
            limit=args.limit,
            architecture=args.architecture,
            model=args.model,
        )
        print(
            json.dumps(
                [
                    {"task_id": r.task_id, "success": r.success, "score": r.score}
                    for r in results
                ],
                indent=2,
            )
        )
        print(f"Wrote task results to {args.out}")
    elif args.cmd == "forex-eval":
        architectures = (
            [Architecture(a) for a in args.architecture] if args.architecture else None
        )
        regimes = (
            [BudgetRegime(r) for r in args.budget_regimes]
            if args.budget_regimes
            else None
        )
        seeds = (
            [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
            if args.seeds
            else None
        )
        rows = run_forex_evaluation(
            args.tasks,
            args.out,
            architectures=architectures,
            budget_regimes=regimes,
            model=args.model,
            limit=args.limit,
            seeds=seeds,
            max_steps=args.max_steps,
            enforce_horizon=True if args.enforce_horizon else None,
            resume=args.resume,
        )
        print(json.dumps(aggregate_by_architecture(rows), indent=2))
        print(f"Wrote forex evaluation to {args.out}")
    elif args.cmd == "publication-eval":
        architectures = (
            [Architecture(a) for a in args.architecture] if args.architecture else None
        )
        regimes = (
            [BudgetRegime(r) for r in args.budget_regimes]
            if args.budget_regimes
            else [BudgetRegime.BALANCED]
        )
        seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        forex_rows = run_forex_evaluation(
            args.forex_tasks,
            out / "forex",
            architectures=architectures,
            budget_regimes=regimes,
            model=args.model,
            limit=args.limit,
            seeds=seeds or [0],
            max_steps=args.forex_max_steps,
        )
        coding_rows = run_coding_evaluation(
            args.coding_tasks,
            out / "coding",
            architectures=architectures,
            budget_regimes=regimes,
            model=args.model,
            limit=args.limit,
            seeds=seeds or [0],
        )
        summary = {
            **evaluation_manifest(
                kind="cross_domain_publication_eval",
                model=args.model or agent_model(),
                seeds=seeds or [0],
                extra={
                    "domains": ["forex", "coding"],
                    "budget_regimes": [r.value for r in regimes],
                },
            ),
            "forex": aggregate_by_architecture(forex_rows),
            "coding": aggregate_by_architecture(coding_rows),
        }
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        write_manifest(out / "manifest.json", summary)
        print(json.dumps(summary, indent=2))
        print(f"Wrote cross-domain publication evaluation to {out}")
    elif args.cmd == "forex-tasks":
        results = run_forex_tasks_file(
            args.tasks,
            args.out,
            limit=args.limit,
            architecture=args.architecture,
            model=args.model,
        )
        print(
            json.dumps(
                [
                    {
                        "task_id": r.task_id,
                        "success": r.success,
                        "score": r.score,
                        "steps": r.steps,
                        "token_cost": r.token_cost,
                        "delayed_recall_success": r.delayed_recall_success,
                    }
                    for r in results
                ],
                indent=2,
            )
        )
        print(f"Wrote task results to {args.out}")
    elif args.cmd == "forex-agent":
        if args.task_id:
            tasks = {t.task_id: t for t in load_forex_tasks(args.tasks)}
            if args.task_id not in tasks:
                raise SystemExit(
                    f"Unknown task_id: {args.task_id}. Available: {', '.join(tasks)}"
                )
            result = run_forex_task(
                tasks[args.task_id],
                architecture=args.architecture,
                budget_regime=args.budget_regime,
                model=args.model or agent_model(),
                orchestrator=args.orchestrator,
                out_dir=args.out,
            )
        elif args.goal:
            max_steps = args.max_steps
            if args.long_horizon and max_steps == 10:
                max_steps = DEFAULT_LONG_HORIZON_MAX_STEPS
            result = run_forex_agent(
                args.goal,
                success_checks=args.success_checks or None,
                architecture=args.architecture,
                budget_regime=args.budget_regime,
                model=args.model or agent_model(),
                max_steps=max_steps,
                allow_orders=args.live_orders,
                max_units=args.max_units,
                long_horizon=args.long_horizon,
                orchestrator=args.orchestrator,
                out_dir=args.out,
            )
        else:
            raise SystemExit("forex-agent requires --goal or --task-id")
        print(
            json.dumps(
                {
                    "task_id": result.task_id,
                    "success": result.success,
                    "score": result.score,
                    "steps": result.steps,
                    "token_cost": result.token_cost,
                    "delayed_recall_success": result.delayed_recall_success,
                    "final_answer": result.final_answer,
                },
                indent=2,
            )
        )
        print(f"Wrote logs to {args.out}")
    elif args.cmd == "forex-benchmark":
        results = run_forex_benchmark(
            out_dir=args.out,
            architecture=args.architecture,
            max_steps=args.max_steps,
            allow_orders=args.live_orders,
        )
        print(
            json.dumps(
                [
                    {"goal": r.goal, "success": r.success, "token_cost": r.token_cost}
                    for r in results
                ],
                indent=2,
            )
        )
        print(f"Wrote benchmark to {args.out}")
    elif args.cmd == "train-rl":
        from .rl.train import train_baham_rl

        result = train_baham_rl(
            out=args.out,
            n_tasks=args.n_tasks,
            imitate_epochs=args.imitate_epochs,
            rl_epochs=args.rl_epochs,
            episodes_per_epoch=args.episodes_per_epoch,
            seed=args.seed,
            regime=args.budget_regime,
            trajectories=args.trajectories,
            mix_synthetic=not args.no_synthetic,
            horizons=args.horizons,
        )
        print(json.dumps(result.__dict__, indent=2))
        print(f"Wrote BA-HAM RL policy to {result.checkpoint}")
        print(f"Wrote RL training manifest to {result.manifest}")
    elif args.cmd == "ablation-eval":
        from .ablation import evaluate_ablations, format_knockout_table

        regimes = (
            [BudgetRegime(r) for r in args.budget_regimes]
            if args.budget_regimes
            else None
        )
        result = evaluate_ablations(
            out=args.out,
            n_tasks=args.n_tasks,
            horizons=args.horizons,
            regimes=regimes,
            seed=args.seed,
            held_out_offset=args.held_out_offset,
        )
        print(format_knockout_table(result.summaries))
        print(f"Wrote RQ2 knockout comparison to {result.out}")
    elif args.cmd == "swebench-predict":
        import random as _random

        from .benchmarks.swebench import (
            DEFAULT_ARCHITECTURES,
            load_instances,
            run_predictions,
        )

        instances = load_instances(args.instances, limit=args.limit)
        if args.sample:
            picked = _random.Random(args.sample_seed).sample(
                instances, min(args.sample, len(instances))
            )
            instances = sorted(picked, key=lambda i: i.instance_id)
        archs = (
            [Architecture(a) for a in args.architecture]
            if args.architecture
            else list(DEFAULT_ARCHITECTURES)
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "instances_selected.txt").write_text(
            "\n".join(i.instance_id for i in instances) + "\n", encoding="utf-8"
        )
        runs = run_predictions(
            instances,
            args.out,
            architectures=archs,
            model=args.model,
            max_steps=args.max_steps,
        )
        print(
            f"wrote predictions for {len(instances)} instances x {len(archs)} architectures "
            f"({len(runs)} new runs) to {args.out}; see {args.out / 'EVALUATE.md'}"
        )
    elif args.cmd == "token-decomposition":
        from .token_decomposition import build_report, write_report

        _, md = write_report(build_report(args.outputs, args.prefix), args.out)
        print(md.read_text(encoding="utf-8"))
    elif args.cmd == "pareto-report":
        from .pareto_report import build_pareto
        from .pareto_report import write_report as write_pareto

        paths = write_pareto(
            build_pareto(args.matrix, replicates=args.replicates), args.out
        )
        print(paths[1].read_text(encoding="utf-8"))
    elif args.cmd == "prereg-analysis":
        from .prereg_analysis import analyze
        from .prereg_analysis import write_report as write_prereg

        arms = {}
        for spec in args.arm:
            name, _, path = spec.partition("=")
            if not path:
                parser.error(f"--arm expects NAME=DIR, got {spec!r}")
            arms[name] = Path(path)
        _, md = write_prereg(analyze(arms, replicates=args.replicates), args.out)
        print(md.read_text(encoding="utf-8"))
    elif args.cmd == "store-matrix":
        from .store_matrix import evaluate_store_matrix, format_matrix_table

        result = evaluate_store_matrix(
            out=args.out,
            n_seeds=args.seeds,
            evidence_style=args.evidence_style,
            query_style=args.query_style,
        )
        print(format_matrix_table(result.summaries))
        print(f"Wrote store matrix ({result.n_rows} rows) to {result.out}")
    elif args.cmd == "eval-rl":
        from .rl.eval import evaluate_controllers

        regimes = (
            [BudgetRegime(r) for r in args.budget_regimes]
            if args.budget_regimes
            else None
        )
        result = evaluate_controllers(
            out=args.out,
            checkpoint=args.checkpoint,
            n_tasks=args.n_tasks,
            horizons=args.horizons,
            regimes=regimes,
            train_seed=args.seed,
            held_out_offset=args.held_out_offset,
        )
        print(
            json.dumps(
                {
                    "checkpoint": result.checkpoint,
                    "held_out_seed_offset": result.held_out_seed_offset,
                    "n_tasks": result.n_tasks,
                    "horizons": result.horizons,
                    "regimes": result.regimes,
                    "summaries": [s.__dict__ for s in result.summaries],
                },
                indent=2,
            )
        )
        print(f"Wrote RQ3 held-out comparison to {result.out}")
    elif args.cmd == "label-offline":
        from .rl.offline_label import label_agent_runs

        result = label_agent_runs(
            args.runs,
            args.out,
            use_hindsight=not args.no_hindsight,
            token_threshold=args.token_threshold,
            limit=args.limit,
        )
        print(
            json.dumps(
                {
                    "written": len(result.written),
                    "skipped": result.skipped,
                    "steps_labeled": result.steps_labeled,
                    "hindsight_overrides": result.hindsight_overrides,
                    "out": str(args.out),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
