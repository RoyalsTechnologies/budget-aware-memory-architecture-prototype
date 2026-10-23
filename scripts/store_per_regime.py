"""Per-regime breakdown of the ten-seed store matrix (exploratory, not registered).

Tables 4.10 and 4.14 pool the strict, balanced and generous regimes. This script
re-runs the deterministic store matrix and reports each architecture's success,
delayed recall, mean tokens and final-pack tokens separately for each regime,
under two conditions:

* the reported condition (labelled evidence, cued request), for BA-HAM hybrid
  and its reference conditions; and
* held-out format H, for the label-free configuration BA-HAM-LF and its two
  registered comparators.

The pooled means it prints must match the thesis tables; the script stops if
they do not. Paired bootstrap intervals (2,000 replicates, seed 0, 95 per cent)
are given for BA-HAM's strict-minus-generous token and success differences.

Run: ``PYTHONPATH=src .venv/bin/python scripts/store_per_regime.py``
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from baham.models import Architecture
from baham.stats import paired_bootstrap, paired_difference
from baham.store_matrix import evaluate_store_matrix

OUT = Path("docs/results/store_per_regime.md")
REGIMES = ("strict", "balanced", "generous")
CONDITIONS = {
    "Reported condition (labelled evidence, cued request)": (
        "marked",
        "cued",
        (
            Architecture.BAHAM_HYBRID,
            Architecture.FIXED_RAG,
            Architecture.SUMMARY_ONLY,
            Architecture.FULL_CONTEXT,
        ),
        Architecture.BAHAM_HYBRID,
        {"baham_hybrid": (0.9630, 149.9)},
    ),
    "Held-out format H": (
        "heldout",
        "heldout",
        (Architecture.BAHAM_LF, Architecture.FIXED_RAG, Architecture.FIXED_RAG_ATOMIC),
        Architecture.BAHAM_LF,
        {"baham_lf": (0.9880, 33.0)},
    ),
}


def main() -> None:
    lines = [
        "# Store matrix by budget regime (exploratory, not registered)",
        "",
        "Ten seeds, 180 instances per regime. Means per regime; tokens are mean tokens per episode, final pack is the scored final retrieval.",
        "",
    ]
    for title, (ev, q, archs, ref, checks) in CONDITIONS.items():
        with tempfile.TemporaryDirectory() as tmp:
            rows = evaluate_store_matrix(
                out=Path(tmp) / "m", architectures=archs, evidence_style=ev, query_style=q
            ).rows
        for arch, (succ, tok) in checks.items():
            sel = [r for r in rows if r.architecture == arch]
            ms = sum(r.success for r in sel) / len(sel)
            mt = sum(r.token_cost for r in sel) / len(sel)
            if round(ms, 4) != succ or round(mt, 1) != tok:
                raise SystemExit(f"pooled check failed for {arch}: {ms:.4f}, {mt:.1f}")
        lines += [f"## {title}", "", "| Architecture | Regime | Success | Delayed recall | Tokens | Final pack |", "|---|---|---|---|---|---|"]
        for a in archs:
            for reg in REGIMES:
                sel = [r for r in rows if r.architecture == a.value and r.budget_regime == reg]
                n = len(sel)
                lines.append(
                    f"| {a.value} | {reg} | {sum(r.success for r in sel)/n:.4f} | "
                    f"{sum(r.delayed_recall for r in sel)/n:.4f} | {sum(r.token_cost for r in sel)/n:.1f} | "
                    f"{sum(r.final_tokens for r in sel)/n:.1f} |"
                )
        by = {
            reg: {(r.task_id, r.seed): r for r in rows if r.architecture == ref.value and r.budget_regime == reg}
            for reg in REGIMES
        }
        keys = sorted(set(by["strict"]) & set(by["generous"]), key=repr)
        tok = {reg: [float(by[reg][k].token_cost) for k in keys] for reg in ("strict", "generous")}
        suc = {reg: [float(by[reg][k].success) for k in keys] for reg in ("strict", "generous")}
        draws, _ = paired_bootstrap(tok, replicates=2000, seed=0)
        dt = paired_difference(tok["strict"], tok["generous"], draws, 0.95)
        ds = paired_difference(suc["strict"], suc["generous"], draws, 0.95)
        lines += [
            "",
            f"{ref.value}, strict minus generous over {len(keys)} instances (95% paired bootstrap): "
            f"tokens {dt.mean:+.1f} [{dt.low:+.1f}, {dt.high:+.1f}]; success {ds.mean:+.4f} [{ds.low:+.4f}, {ds.high:+.4f}].",
            "",
        ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
