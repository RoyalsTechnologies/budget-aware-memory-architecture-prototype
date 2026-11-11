"""Sensitivity of the registered contrasts to the bootstrap's resampling unit.

The registered analyses resample task-seed instances (54 units), as their
registrations specify. The three seeds of a task share that task's goal, rules
and checks, so they may be correlated. This exploratory script recomputes the
confirmatory contrasts of the second and fourth runs with the task as the
resampling unit (18 clusters, all seeds of a task kept together) and prints
both versions side by side. It is not part of any registration, and it does not
replace the registered verdicts.

Same settings otherwise: 2,000 replicates, seed 0, Bonferroni-adjusted 99.17
per cent percentile intervals, margin 0.10.

Run: ``PYTHONPATH=src .venv/bin/python scripts/task_clustered_intervals.py``
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from baham.stats import interval, paired_bootstrap, paired_difference

RUNS = {
    "Second run (Llama-3.3-70B)": Path("outputs/prereg_t1_t18_v2/confirmatory/primary/summary.json"),
    "Fourth run (Qwen3-235B)": Path("outputs/prereg_t1_t18_v4/confirmatory/primary/summary.json"),
}
BASELINES = {"budgeted_retrieval": "Budgeted Retrieval", "hiagent_paper": "HiAgent", "apc_paper": "APC"}
LEVEL = 1 - 0.05 / 6
MARGIN = 0.10
OUT = Path("docs/results/task_clustered_intervals.md")


def load(path: Path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    archs = ["baham", *BASELINES]
    by = {a: {} for a in archs}
    bad = set()
    for r in rows:
        if r["architecture"] not in by:
            continue
        key = (r["task_id"], int(r["seed"]))
        if r.get("error"):
            bad.add(key)
        by[r["architecture"]][key] = r
    keys = sorted(set.intersection(*(set(v) for v in by.values())) - bad, key=repr)
    return by, keys


def task_draws(keys, replicates=2000, seed=0):
    tasks = sorted({t for t, _ in keys})
    members = {t: [i for i, (tt, _) in enumerate(keys) if tt == t] for t in tasks}
    rng = random.Random(seed)
    return [[i for t in rng.choices(tasks, k=len(tasks)) for i in members[t]] for _ in range(replicates)]


def diff_interval(a, b, draws):
    point = (sum(a) - sum(b)) / len(a)
    reps = [sum(a[i] - b[i] for i in d) / len(d) for d in draws]
    return interval(point, reps, LEVEL)


def main() -> None:
    lines = [
        "# Registered contrasts under task-level resampling (exploratory, not registered)",
        "",
        "BA-HAM minus baseline, 99.17% percentile intervals, 2,000 replicates, seed 0. "
        "The registered unit is the task-seed instance; the alternative keeps all seeds of a task together.",
        "",
    ]
    for title, path in RUNS.items():
        by, keys = load(path)
        n_tasks = len({t for t, _ in keys})
        succ = {a: [float(bool(by[a][k]["success"])) for k in keys] for a in by}
        tok = {a: [float(by[a][k]["token_cost"]) for k in keys] for a in by}
        inst_draws, _ = paired_bootstrap(succ, replicates=2000, seed=0)
        t_draws = task_draws(keys)
        lines += [
            f"## {title}: {len(keys)} instances, {n_tasks} tasks",
            "",
            "| Baseline | Δ success, instance unit | H2 | Δ success, task unit | H2 | Δ tokens, task unit | H1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for arch, name in BASELINES.items():
            si = paired_difference(succ["baham"], succ[arch], inst_draws, LEVEL)
            st = diff_interval(succ["baham"], succ[arch], t_draws)
            tt = diff_interval(tok["baham"], tok[arch], t_draws)
            lines.append(
                f"| {name} | {si.mean:+.3f} [{si.low:+.3f}, {si.high:+.3f}] | {'holds' if si.low > -MARGIN else 'fails'} "
                f"| {st.mean:+.3f} [{st.low:+.3f}, {st.high:+.3f}] | {'holds' if st.low > -MARGIN else 'fails'} "
                f"| {tt.mean:+.0f} [{tt.low:+.0f}, {tt.high:+.0f}] | {'holds' if tt.high < 0 else 'fails'} |"
            )
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
