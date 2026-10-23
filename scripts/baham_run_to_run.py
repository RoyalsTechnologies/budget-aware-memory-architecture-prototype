"""Run-to-run variability of BA-HAM's success on Llama-3.3-70B (exploratory).

BA-HAM ran unchanged in three registered runs on the same model, tasks, seeds
and settings: the second run (v2), stage 1 of the third run (window) and
stage 2 of the third run (fidelity). This script compares the three on the 54
shared task-seed instances with the same paired bootstrap as the registered
analyses (2,000 replicates, seed 0, 95 per cent intervals). It is not part of
any registration.

Run: ``PYTHONPATH=src .venv/bin/python scripts/baham_run_to_run.py``
"""

from __future__ import annotations

import json
from pathlib import Path

from baham.stats import interval, paired_bootstrap, paired_difference

RUNS = {
    "v2": Path("outputs/prereg_t1_t18_v2/confirmatory/primary/summary.json"),
    "v3_window": Path("outputs/prereg_t1_t18_v3/window/summary.json"),
    "v3_fidelity": Path("outputs/prereg_t1_t18_v3/fidelity/summary.json"),
}
OUT = Path("docs/results/baham_run_to_run.md")


def load(path: Path) -> dict[tuple[str, int], float]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        (r["task_id"], int(r["seed"])): float(bool(r["success"]))
        for r in rows
        if r["architecture"] == "baham" and not r.get("error")
    }


def main() -> None:
    data = {k: load(p) for k, p in RUNS.items()}
    keys = sorted(set.intersection(*(set(d) for d in data.values())), key=repr)
    series = {k: [d[i] for i in keys] for k, d in data.items()}
    draws, means = paired_bootstrap(series, replicates=2000, seed=0)
    n = len(keys)
    lines = [
        "# BA-HAM run-to-run variability (exploratory, not registered)",
        "",
        f"Shared instances: {n}. Paired bootstrap over task–seed instances, 2,000 replicates, seed 0, 95% intervals.",
        "",
        "| Run | Success |",
        "|---|---|",
    ]
    for k, v in series.items():
        iv = interval(sum(v) / n, means[k], 0.95)
        lines.append(f"| {k} | {iv.mean:.3f} [{iv.low:.3f}, {iv.high:.3f}] |")
    lines += ["", "| Contrast | Δ success |", "|---|---|"]
    for a, b in (("v3_window", "v3_fidelity"), ("v3_window", "v2"), ("v3_fidelity", "v2")):
        d = paired_difference(series[a], series[b], draws, 0.95)
        lines.append(f"| {a} − {b} | {d.mean:+.3f} [{d.low:+.3f}, {d.high:+.3f}] |")
    outcomes = list(zip(*series.values()))
    all3 = sum(1 for o in outcomes if all(o))
    none3 = sum(1 for o in outcomes if not any(o))
    same12 = sum(1 for x, y in zip(series["v3_window"], series["v3_fidelity"]) if x == y)
    lines += [
        "",
        f"Instances solved in all three runs: {all3}; in none: {none3}; mixed: {n - all3 - none3}.",
        f"Stage 1 and stage 2 of the third run agree on {same12} of {n} instances.",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
