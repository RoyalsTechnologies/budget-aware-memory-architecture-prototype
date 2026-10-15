"""Registered evaluation of BA-HAM-LF (docs/PREREG_LABEL_FREE_FIX.md).

Runs once. Primary P1/P2 on held-out format H with Bonferroni-adjusted 98.75%
paired cluster-bootstrap intervals; secondary S1 (wording), S2 (seen
conditions) and S3 (final-pack tokens). Writes outputs/label_free_fix/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from baham.models import Architecture as A
from baham.stats import cluster_means, paired_bootstrap, paired_difference
from baham.store_matrix import evaluate_store_matrix

OUT = Path("outputs/label_free_fix")
LEVEL = 1 - 0.05 / 4  # four primary tests
MARGIN = 0.05
REPLICATES, SEED = 2000, 0
LF, BR, BRA = "baham_lf", "fixed_rag", "fixed_rag_atomic"


def run(name: str, archs: tuple[A, ...], evidence: str, query: str) -> Path:
    out = OUT / name
    evaluate_store_matrix(
        out=out, architectures=archs, evidence_style=evidence, query_style=query
    )
    return out


def per_instance(rows_csv: Path, metric: str) -> dict:
    rows = list(csv.DictReader(rows_csv.open()))
    _, per = cluster_means(
        rows,
        group_key=lambda r: r["architecture"],
        cluster_key=lambda r: (r["task_id"], r["seed"]),
        metric=lambda r: float(r[metric]),
    )
    return per


def contrast(out: Path, a: str, b: str, metric: str, level: float) -> dict:
    per = per_instance(out / "rows.csv", metric)
    draws, _ = paired_bootstrap(per, replicates=REPLICATES, seed=SEED)
    iv = paired_difference(per[a], per[b], draws, level=level)
    return {"mean": iv.mean, "low": iv.low, "high": iv.high, "level": level}


def means(out: Path) -> dict:
    s = json.loads((out / "summary.json").read_text())["summaries"]
    return {r["architecture"]: r for r in s}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    primary = run(
        "heldout_primary",
        (A.BAHAM_LF, A.FIXED_RAG, A.FIXED_RAG_ATOMIC, A.FULL_CONTEXT, A.SUMMARY_ONLY),
        "heldout",
        "heldout",
    )
    s1 = run("heldout_cued_request", (A.BAHAM_LF,), "heldout", "cued")
    seen = {
        f"seen_{e}_{q}": run(
            f"seen_{e}_{q}", (A.BAHAM_LF, A.FIXED_RAG, A.FIXED_RAG_ATOMIC), e, q
        )
        for e in ("marked", "unmarked")
        for q in ("cued", "neutral")
    }

    result: dict = {
        "level": LEVEL,
        "margin": MARGIN,
        "primary": {},
        "s3_final_pack": {},
    }
    for label, comp in (("P1_vs_BR", BR), ("P2_vs_BR_atomic", BRA)):
        tok = contrast(primary, LF, comp, "token_cost", LEVEL)
        suc = contrast(primary, LF, comp, "success", LEVEL)
        result["primary"][label] = {
            "d_tokens": tok,
            "d_success": suc,
            "cheaper": tok["high"] < 0,
            "non_inferior": suc["low"] > -MARGIN,
            "pass": tok["high"] < 0 and suc["low"] > -MARGIN,
        }
        result["s3_final_pack"][label] = contrast(
            primary, LF, comp, "final_tokens", LEVEL
        )
    p1 = result["primary"]["P1_vs_BR"]["pass"]
    p2 = result["primary"]["P2_vs_BR_atomic"]["pass"]
    result["conclusion"] = (
        "controller adds value beyond segment granularity"
        if p1 and p2
        else "saving comes from segment granularity; controller not shown to add value"
        if p1
        else "fix does not restore the advantage over Budgeted Retrieval"
    )
    result["primary_means"] = means(primary)
    result["s1"] = {
        "heldout_request": means(primary)[LF]["mean_success"],
        "cued_request": means(s1)[LF]["mean_success"],
    }
    result["s1"]["abs_diff"] = abs(
        result["s1"]["heldout_request"] - result["s1"]["cued_request"]
    )
    result["s1"]["within_0.02"] = result["s1"]["abs_diff"] <= 0.02
    result["s2_seen"] = {k: means(v) for k, v in seen.items()}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: result[k] for k in ("primary", "s3_final_pack", "conclusion", "s1")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
