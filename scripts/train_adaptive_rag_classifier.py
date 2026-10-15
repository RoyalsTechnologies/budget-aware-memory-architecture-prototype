"""Train the Adaptive-RAG query-complexity classifier (Jeong et al. 2024, §3.2, §4.4).

§4.4 trains the classifier on queries from the same datasets as the test
queries, disjoint from them. The live test queries are forex agent steps (goal
+ latest raw MT5 JSON observation), so the primary training data is IN-DOMAIN:
synthetic forex-style episodes from ``baham.baselines.adaptive_rag_training``
(live-format goals and observations whose goals, instruments, settings, values
and rules are disjoint from T1–T18; enforced by
tests/test_adaptive_rag_training.py). No T1–T18 goal text or run log is read
here.

A second configuration adds the store-simulator steps
(``baham.store_matrix.build_instances`` seeds 0-11, three formats) to the
training folds. Both are reported; the one with the better held-out accuracy
on the synthetic forex families is committed.

Labels follow §3.2's automatic procedure (``build_label``), with the live
policy's query, document text, dedup, BM25 and packing: A if goal + latest
observation already holds the step's needed facts, else B if one BM25
retrieval within the cap adds them, else C if the (simulated) IRCoT multi-step
retrieval does, else the inductive-bias fallback (B for one needed fact, C for
several). Labelling uses the balanced regime (k = 3, cap = 130).

Held-out evaluation and checkpoint selection (§4.4: best validation epoch):
leave-one-family-out cross-validation over the 8 synthetic task families (the
held-out family never appears in training). The committed model is trained on
all data of the chosen configuration at the chosen iteration count and written
to src/baham/baselines/data/adaptive_rag_classifier.json.

Usage: PYTHONPATH=src .venv/bin/python scripts/train_adaptive_rag_classifier.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from baham.baselines.adaptive_rag_classifier import (
    DEFAULT_PATH,
    LABELS,
    QueryComplexityClassifier,
    TrainingExample,
    examples_from_task,
)
from baham.baselines.adaptive_rag_training import (
    examples_from_episode,
    generate_episodes,
)
from baham.budgets import get_budget
from baham.store_matrix import build_instances

EPISODES_PER_FAMILY = 40
GENERATOR_SEED = 0
STORE_SEEDS = 12  # seeds 0-11
STORE_FORMATS = (("marked", "cued"), ("unmarked", "neutral"), ("heldout", "heldout"))
ITERATION_GRID = (200, 400, 800, 1600, 3200)


def synthetic_rows(k: int, cap: int) -> list[TrainingExample]:
    rows: list[TrainingExample] = []
    for episode in generate_episodes(EPISODES_PER_FAMILY, seed=GENERATOR_SEED):
        rows.extend(examples_from_episode(episode, k=k, cap=cap))
    return rows


def store_rows(k: int, cap: int) -> list[TrainingExample]:
    rows: list[TrainingExample] = []
    for evidence_style, query_style in STORE_FORMATS:
        for task in build_instances(
            STORE_SEEDS, evidence_style=evidence_style, query_style=query_style
        ):
            rows.extend(examples_from_task(task, k=k, cap=cap))
    return rows


def describe(rows: list[TrainingExample]) -> dict:
    return {
        "examples": len(rows),
        "labels": dict(sorted(Counter(r.label for r in rows).items())),
        "label_sources": dict(sorted(Counter(r.source for r in rows).items())),
        "labels_by_kind": {
            kind: dict(sorted(Counter(r.label for r in rows if r.kind == kind).items()))
            for kind in sorted({r.kind for r in rows})
        },
    }


def leave_one_family_out(
    syn: list[TrainingExample], extra: list[TrainingExample]
) -> dict:
    """Held-out accuracy on each synthetic family, trained on the others (+ extra)."""
    families = sorted({r.base_task_id for r in syn})
    hits: dict[int, Counter] = {it: Counter() for it in ITERATION_GRID}
    per_family: dict[int, dict[str, float]] = {it: {} for it in ITERATION_GRID}
    for family in families:
        train = [r for r in syn if r.base_task_id != family] + extra
        val = [r for r in syn if r.base_task_id == family]
        models = QueryComplexityClassifier.fit_checkpoints(
            [r.text for r in train],
            [r.label for r in train],
            checkpoints=ITERATION_GRID,
        )
        for it, model in models.items():
            ok = 0
            for r in val:
                hit = int(model.predict(r.text) == r.label)
                ok += hit
                hits[it][r.label] += hit
            per_family[it][family] = round(ok / len(val), 4)
    n_by_label = Counter(r.label for r in syn)
    out = {}
    for it in ITERATION_GRID:
        out[it] = {
            "accuracy": round(sum(hits[it].values()) / len(syn), 4),
            "recall_by_label": {
                label: round(hits[it][label] / n_by_label[label], 4)
                if n_by_label[label]
                else None
                for label in LABELS
            },
            "accuracy_by_family": per_family[it],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--regime", default="balanced")
    args = parser.parse_args()

    budget = get_budget(args.regime)
    k, cap = budget.max_retrievals_per_step, budget.max_context_tokens
    syn = synthetic_rows(k, cap)
    store = store_rows(k, cap)
    print("synthetic:", json.dumps(describe(syn)))
    print("store:", json.dumps(describe(store)))
    syn_majority = max(Counter(r.label for r in syn).values()) / len(syn)

    configs = {"synthetic": [], "synthetic+store": store}
    cv = {}
    for name, extra in configs.items():
        cv[name] = leave_one_family_out(syn, extra)
        for it in ITERATION_GRID:
            res = cv[name][it]
            print(
                f"[{name}] LOFO held-out @ {it}: acc={res['accuracy']:.4f} "
                f"recall={res['recall_by_label']}",
                flush=True,
            )
    best_name, best_it = max(
        ((n, it) for n in configs for it in ITERATION_GRID),
        key=lambda c: (cv[c[0]][c[1]]["accuracy"], c[0] == "synthetic", -c[1]),
    )
    train = syn + configs[best_name]
    info = {
        "version": 2,
        "paper": "Jeong et al. 2024 (Adaptive-RAG) §3.2, §4.4",
        "trained_on": (
            f"{best_name}: synthetic live-format forex episodes "
            f"({EPISODES_PER_FAMILY}/family x 8 families, generator seed "
            f"{GENERATOR_SEED})"
            + (
                f" + store simulator seeds 0-{STORE_SEEDS - 1}"
                if best_name != "synthetic"
                else ""
            )
        ),
        "labelling_regime": args.regime,
        "labelling_k": k,
        "labelling_cap_tokens": cap,
        "synthetic_data": describe(syn),
        "store_data": describe(store),
        "label_distribution": dict(sorted(Counter(r.label for r in train).items())),
        "configuration": best_name,
        "iterations": best_it,
        "learning_rate": 1.0,
        "l2": 1e-4,
        "heldout": "leave-one-synthetic-family-out",
        "heldout_accuracy": cv[best_name][best_it]["accuracy"],
        "heldout_recall_by_label": cv[best_name][best_it]["recall_by_label"],
        "heldout_accuracy_by_family": cv[best_name][best_it]["accuracy_by_family"],
        "synthetic_majority_baseline": round(syn_majority, 4),
        "cv_accuracy": {
            name: {str(it): cv[name][it]["accuracy"] for it in ITERATION_GRID}
            for name in configs
        },
        "cv_recall_at_best_iterations": {
            name: cv[name][best_it]["recall_by_label"] for name in configs
        },
    }
    model = QueryComplexityClassifier.fit(
        [r.text for r in train], [r.label for r in train], iterations=best_it
    )
    info["train_accuracy_synthetic"] = round(
        sum(model.predict(r.text) == r.label for r in syn) / len(syn), 4
    )
    model.info = info
    model.save(args.out)
    print(json.dumps(info, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
