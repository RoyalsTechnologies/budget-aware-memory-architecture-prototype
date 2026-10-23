"""Regenerate the store-protocol claims that had no stored artefact.

Pre-submission audit (2026-10-22) found three thesis claims whose numbers dated
from an early prototype and could not be reproduced from any stored output:

1. Table A.4 (formerly Table 4.21), the three-way store comparison (BA-HAM, HiAgent, APC).
2. Section 4.10, weight sensitivity of the utility score (±20%).
3. Section 3.5.2, how often the utility ranking is reached in the main
   configuration.

This script recomputes all three with the current code, on the same
deterministic store matrix as Tables 4.10–4.11 (10 seeds, 180 instances,
three regimes, labelled evidence, cued request), and writes
``outputs/store_claims/`` (JSON and Markdown).

Run: ``PYTHONPATH=src .venv/bin/python scripts/regenerate_store_claims.py``
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import baham.ablation as ablation
import baham.memory as memory
from baham.models import Architecture
from baham.store_matrix import evaluate_store_matrix

OUT = Path("outputs/store_claims")


def summarise(rows, arch: str) -> dict[str, float]:
    sel = [r for r in rows if r.architecture == arch]
    n = len(sel)
    return {
        "n_rows": n,
        "success": sum(r.success for r in sel) / n,
        "delayed_recall": sum(r.delayed_recall for r in sel) / n,
        "tokens": sum(r.token_cost for r in sel) / n,
        "cns": sum(r.success / max(1, r.token_cost) for r in sel) / n,
    }


def run(architectures: tuple[Architecture, ...]):
    with tempfile.TemporaryDirectory() as tmp:
        return evaluate_store_matrix(
            out=Path(tmp) / "m", architectures=architectures
        ).rows


def three_way() -> dict[str, dict[str, float]]:
    archs = (Architecture.BAHAM_HYBRID, Architecture.HIAGENT, Architecture.AGENTIC_PLAN_CACHING)
    rows = run(archs)
    return {a.value: summarise(rows, a.value) for a in archs}


def weight_sensitivity() -> dict[str, object]:
    arch = Architecture.BAHAM_HYBRID
    base = summarise(run((arch,)), arch.value)
    original_budget = ablation.get_budget
    results = {}
    for name in ("salience", "relevance", "cost", "risk"):
        for factor in (0.8, 1.2):
            saved = (memory.UTILITY_SALIENCE_WEIGHT, memory.UTILITY_RELEVANCE_WEIGHT)
            try:
                if name == "salience":
                    memory.UTILITY_SALIENCE_WEIGHT = saved[0] * factor
                elif name == "relevance":
                    memory.UTILITY_RELEVANCE_WEIGHT = saved[1] * factor
                else:
                    field = "cost_weight" if name == "cost" else "risk_weight"

                    def scaled(regime, _f=field, _k=factor):
                        b = original_budget(regime)
                        return dataclasses.replace(b, **{_f: getattr(b, _f) * _k})

                    ablation.get_budget = scaled
                s = summarise(run((arch,)), arch.value)
            finally:
                memory.UTILITY_SALIENCE_WEIGHT, memory.UTILITY_RELEVANCE_WEIGHT = saved
                ablation.get_budget = original_budget
            s["cns_change_pct"] = 100 * (s["cns"] - base["cns"]) / base["cns"]
            results[f"{name}x{factor}"] = s
    worst = max(abs(v["cns_change_pct"]) for v in results.values())
    return {"baseline": base, "perturbed": results, "max_abs_cns_change_pct": worst}


def utility_reach() -> dict[str, int]:
    """Count retrieve_baham calls and how many reach the utility-scoring loop."""
    counts = {"retrieve_calls": 0, "calls_reaching_scoring": 0}
    original_retrieve = memory.MemoryStore.retrieve_baham
    originals = {"relevance": memory.relevance, "hybrid_relevance": memory.hybrid_relevance}
    in_call = {"scored": False}

    def counting(fn):
        def wrapper(*a, **k):
            frame = sys._getframe(1)
            if frame.f_code.co_name == "retrieve_baham":
                in_call["scored"] = True
            return fn(*a, **k)

        return wrapper

    def retrieve(self, *a, **k):
        counts["retrieve_calls"] += 1
        in_call["scored"] = False
        out = original_retrieve(self, *a, **k)
        counts["calls_reaching_scoring"] += int(in_call["scored"])
        return out

    memory.relevance = counting(originals["relevance"])
    memory.hybrid_relevance = counting(originals["hybrid_relevance"])
    memory.MemoryStore.retrieve_baham = retrieve
    try:
        run((Architecture.BAHAM_HYBRID,))
    finally:
        memory.relevance = originals["relevance"]
        memory.hybrid_relevance = originals["hybrid_relevance"]
        memory.MemoryStore.retrieve_baham = original_retrieve
    return counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "three_way": three_way(),
        "weight_sensitivity": weight_sensitivity(),
        "utility_reach": utility_reach(),
    }
    (OUT / "store_claims.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    tw = result["three_way"]
    ws = result["weight_sensitivity"]
    ur = result["utility_reach"]
    lines = [
        "# Regenerated store claims",
        "",
        "Ten-seed store matrix, 180 instances × 3 regimes, labelled evidence, cued request.",
        "",
        "## Three-way comparison",
        "",
        "| Architecture | Success | Delayed recall | Tokens |",
        "|---|---|---|---|",
    ]
    for a, v in tw.items():
        lines.append(f"| {a} | {v['success']:.4f} | {v['delayed_recall']:.4f} | {v['tokens']:.2f} |")
    lines += [
        "",
        "## Weight sensitivity (BA-HAM hybrid, CNS change vs unperturbed)",
        "",
        "| Perturbation | Success | Tokens | CNS change |",
        "|---|---|---|---|",
    ]
    for k, v in ws["perturbed"].items():
        lines.append(f"| {k} | {v['success']:.4f} | {v['tokens']:.2f} | {v['cns_change_pct']:+.2f}% |")
    lines += [
        "",
        f"Maximum absolute CNS change: {ws['max_abs_cns_change_pct']:.2f}%.",
        "",
        "## Utility-ranking reach (BA-HAM hybrid)",
        "",
        f"{ur['calls_reaching_scoring']} of {ur['retrieve_calls']} retrieve calls reached the utility-scoring loop.",
    ]
    (OUT / "store_claims.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
