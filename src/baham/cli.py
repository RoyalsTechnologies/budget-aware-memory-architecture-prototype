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
from .agents.coding import load_coding_tasks
from .agents.forex import run_forex_agent, run_forex_benchmark
from .config import PROJECT_ROOT, agent_model
from .empirical import run_empirical
from .evaluation import aggregate_by_architecture, run_experiment
from .integrations.oanda import smoke_test_json
from .models import Architecture, BudgetRegime


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="baham", description="BA-HAM research prototype CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run deterministic baseline and BA-HAM evaluation")
    run.add_argument("--out", type=Path, default=Path("outputs/demo"))
    run.add_argument(
        "--ablations", action="store_true", help="include BA-HAM ablation architectures"
    )
    run.add_argument(
        "--short-only",
        action="store_true",
        help="exclude explicit 10+ step long-horizon tasks",
    )
    run.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="number of deterministic seeded task variants to run",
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
    inspect = sub.add_parser("inspect", help="print a compact ranking from summary.csv")
    inspect.add_argument("csv_path", type=Path)
    sub.add_parser("oanda-smoke", help="verify OANDA practice API connectivity")
    coding = sub.add_parser(
        "coding-agent", help="run a real LLM coding agent with repo tools"
    )
    coding.add_argument("--goal", help="task goal for the agent")
    coding.add_argument("--task-id", help="run a predefined task from --tasks file")
    coding.add_argument(
        "--tasks", type=Path, default=Path("data/tasks/coding_agent.jsonl")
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
                "magma",
            }
        ],
    )
    coding.add_argument(
        "--budget-regime",
        default=BudgetRegime.BALANCED.value,
        choices=[r.value for r in BudgetRegime],
    )
    coding.add_argument("--model", default=None)
    coding.add_argument("--max-steps", type=int, default=15)
    coding.add_argument("--out", type=Path, default=Path("outputs/coding_agent"))
    coding_bench = sub.add_parser(
        "coding-benchmark", help="run default coding-agent goals"
    )
    coding_bench.add_argument(
        "--out", type=Path, default=Path("outputs/coding_benchmark")
    )
    coding_bench.add_argument("--architecture", default=Architecture.BAHAM.value)
    coding_bench.add_argument("--max-steps", type=int, default=12)
    coding_bench.add_argument("--model", default=None)
    coding_tasks = sub.add_parser(
        "coding-tasks", help="run coding agent tasks from a JSONL file"
    )
    coding_tasks.add_argument(
        "--tasks", type=Path, default=Path("data/tasks/coding_agent.jsonl")
    )
    coding_tasks.add_argument("--out", type=Path, default=Path("outputs/coding_tasks"))
    coding_tasks.add_argument("--architecture", default=Architecture.BAHAM.value)
    coding_tasks.add_argument("--model", default=None)
    coding_tasks.add_argument("--limit", type=int, default=None)
    forex = sub.add_parser(
        "forex-agent", help="run a real LLM forex agent against OANDA practice API"
    )
    forex.add_argument("--goal", required=True)
    forex.add_argument("--architecture", default=Architecture.BAHAM.value)
    forex.add_argument(
        "--budget-regime",
        default=BudgetRegime.BALANCED.value,
        choices=[r.value for r in BudgetRegime],
    )
    forex.add_argument("--model", default=None)
    forex.add_argument("--max-steps", type=int, default=10)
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
    args = parser.parse_args(argv)
    if args.cmd == "run":
        results = run_experiment(
            args.out,
            include_ablations=args.ablations,
            include_long=not args.short_only,
            seeds=args.seeds,
        )
        print(json.dumps(aggregate_by_architecture(results), indent=2))
        print(f"Wrote results to {args.out}")
    elif args.cmd == "empirical-run":
        run_empirical(
            args.tasks,
            args.out,
            args.model,
            budget_tokens=args.budget_tokens,
            limit=args.limit,
        )
        print(f"Wrote empirical results to {args.out}")
    elif args.cmd == "inspect":
        with args.csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: float(r["cost_normalized_success"]), reverse=True)
        for r in rows[:10]:
            print(
                f"{r['architecture']:14s} {r['budget_regime']:9s} {r['task_id']:20s} success={r['success']} cost={r['token_cost']} cns={r['cost_normalized_success']}"
            )
    elif args.cmd == "oanda-smoke":
        print(smoke_test_json())
    elif args.cmd == "coding-agent":
        if args.task_id:
            tasks = {t.task_id: t for t in load_coding_tasks(args.tasks)}
            if args.task_id not in tasks:
                raise SystemExit(
                    f"Unknown task_id: {args.task_id}. Available: {', '.join(tasks)}"
                )
            task = tasks[args.task_id]
            result = run_coding_agent(
                task.goal,
                task_id=task.task_id,
                success_checks=task.success_checks,
                verify_tests=task.verify_tests,
                allow_write=task.allow_write,
                workspace=args.workspace,
                architecture=args.architecture,
                budget_regime=args.budget_regime,
                model=args.model or agent_model(),
                max_steps=task.max_steps,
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
    elif args.cmd == "forex-agent":
        result = run_forex_agent(
            args.goal,
            architecture=args.architecture,
            budget_regime=args.budget_regime,
            model=args.model or agent_model(),
            max_steps=args.max_steps,
            allow_orders=args.live_orders,
            max_units=args.max_units,
            out_dir=args.out,
        )
        print(
            json.dumps(
                {
                    "success": result.success,
                    "steps": result.steps,
                    "token_cost": result.token_cost,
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


if __name__ == "__main__":
    main()
