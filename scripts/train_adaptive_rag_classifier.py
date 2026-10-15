"""Train the Adaptive-RAG query-complexity classifier (Jeong et al. 2024, §3.2, §4.4).

§4.4 trains the classifier on queries from the same datasets as the test
queries, disjoint from them. The live test queries are forex agent steps
(``step_query``: goal + last stated thought + latest raw MT5 observation), so
the primary training data is IN-DOMAIN: synthetic forex-style episodes from
``baham.baselines.adaptive_rag_training`` that reproduce the STRICT comparison
harness (no steering, no auto-finish, no repeat rejection, no rule gate; the
horizon floor stays), with goals, instruments, settings, values and rules
disjoint from T1–T18 (enforced by tests/test_adaptive_rag_training.py). No
T1–T18 goal text or run log is read here.

A second configuration adds the store-simulator steps
(``baham.store_matrix.build_instances`` seeds 0-11, three formats) to the
training data. Both are reported.

Labels follow §3.2's automatic procedure (``build_label``) with the live
policy's query, passages, dedup, BM25 and newest-first IRCoT packing: A if the
no-retrieval context already holds the step's needed facts, else B if one BM25
retrieval within the cap adds them, else C if the (simulated) IRCoT multi-step
retrieval does, else the inductive-bias fallback (B for one needed fact, C for
several). Labelling uses the balanced regime (k = 3, cap = 130).

Evaluation (nested, so selection never sees the reported test fold):
for each of the 8 synthetic task families as the TEST family, two other
families are the VALIDATION split and the remaining five the inner training
split. For each configuration the iteration count is selected on validation
(§4.4: best validation checkpoint), the model is refit on all seven
non-test families at that count, and scored on the test family. The
"selected" row picks, per fold, the configuration with the better validation
accuracy. The committed model uses the configuration and iteration count
selected most often across folds, trained on all eight families, and is
written to src/baham/baselines/data/adaptive_rag_classifier.json.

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
ITERATION_GRID = (100, 200, 400, 800, 1600)
N_VALIDATION_FAMILIES = 2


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


def _fit(rows: list[TrainingExample], iterations: int) -> QueryComplexityClassifier:
    return QueryComplexityClassifier.fit(
        [r.text for r in rows], [r.label for r in rows], iterations=iterations
    )


def _acc(model: QueryComplexityClassifier, rows: list[TrainingExample]) -> float:
    return sum(model.predict(r.text) == r.label for r in rows) / max(1, len(rows))


def nested_evaluation(syn: list[TrainingExample], configs: dict) -> dict:
    families = sorted({r.base_task_id for r in syn})
    folds = []
    for i, test_family in enumerate(families):
        rest = [f for f in families if f != test_family]
        val_families = {rest[(i + j) % len(rest)] for j in range(N_VALIDATION_FAMILIES)}
        inner = [r for r in syn if r.base_task_id in set(rest) - val_families]
        val = [r for r in syn if r.base_task_id in val_families]
        outer_train = [r for r in syn if r.base_task_id != test_family]
        test = [r for r in syn if r.base_task_id == test_family]
        fold = {"test_family": test_family, "validation": sorted(val_families)}
        for name, extra in configs.items():
            models = QueryComplexityClassifier.fit_checkpoints(
                [r.text for r in inner + extra],
                [r.label for r in inner + extra],
                checkpoints=ITERATION_GRID,
            )
            val_acc = {it: _acc(m, val) for it, m in models.items()}
            best_it = max(ITERATION_GRID, key=lambda it: (val_acc[it], -it))
            model = _fit(outer_train + extra, best_it)
            hits = Counter()
            for r in test:
                hits[r.label] += int(model.predict(r.text) == r.label)
            fold[name] = {
                "iterations": best_it,
                "validation_accuracy": round(val_acc[best_it], 4),
                "test_accuracy": round(sum(hits.values()) / len(test), 4),
                "test_hits": dict(hits),
                "test_n": dict(Counter(r.label for r in test)),
            }
            print(f"  fold {test_family} [{name}]: {fold[name]}", flush=True)
        fold["selected"] = max(
            configs,
            key=lambda n: (fold[n]["validation_accuracy"], n == "synthetic"),
        )
        folds.append(fold)

    def pooled(pick) -> dict:
        hits, n = Counter(), Counter()
        for fold in folds:
            res = fold[pick(fold)]
            hits.update(res["test_hits"])
            n.update(res["test_n"])
        return {
            "test_accuracy": round(sum(hits.values()) / sum(n.values()), 4),
            "recall_by_label": {
                label: round(hits[label] / n[label], 4) if n[label] else None
                for label in LABELS
            },
            "accuracy_by_family": {
                fold["test_family"]: fold[pick(fold)]["test_accuracy"] for fold in folds
            },
        }

    summary = {name: pooled(lambda f, n=name: n) for name in configs}
    summary["selected"] = pooled(lambda f: f["selected"])
    return {"folds": folds, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--regime", default="balanced")
    args = parser.parse_args()

    budget = get_budget(args.regime)
    k, cap = budget.max_retrievals_per_step, budget.max_context_tokens
    syn = synthetic_rows(k, cap)
    store = store_rows(k, cap)
    print("synthetic:", json.dumps(describe(syn)), flush=True)
    print("store:", json.dumps(describe(store)), flush=True)
    majority = max(Counter(r.label for r in syn).values()) / len(syn)

    configs = {"synthetic": [], "synthetic+store": store}
    evaluation = nested_evaluation(syn, configs)
    for name, res in evaluation["summary"].items():
        print(f"[{name}] nested test: {res}", flush=True)

    config = Counter(f["selected"] for f in evaluation["folds"]).most_common()
    best_count = config[0][1]
    chosen = sorted(
        (name for name, c in config if c == best_count),
        key=lambda n: n != "synthetic",
    )[0]
    its = Counter(f[chosen]["iterations"] for f in evaluation["folds"]).most_common()
    top = its[0][1]
    iterations = min(it for it, c in its if c == top)
    train = syn + configs[chosen]
    info = {
        "version": 3,
        "paper": "Jeong et al. 2024 (Adaptive-RAG) §3.2, §4.4",
        "query": "step_query: goal + last stated thought + latest observation",
        "trained_on": (
            f"{chosen}: synthetic strict-harness live-format forex episodes "
            f"({EPISODES_PER_FAMILY}/family x 8 families, generator seed "
            f"{GENERATOR_SEED})"
            + (
                f" + store simulator seeds 0-{STORE_SEEDS - 1}"
                if chosen != "synthetic"
                else ""
            )
        ),
        "labelling_regime": args.regime,
        "labelling_k": k,
        "labelling_cap_tokens": cap,
        "synthetic_data": describe(syn),
        "store_data": describe(store),
        "label_distribution": dict(sorted(Counter(r.label for r in train).items())),
        "configuration": chosen,
        "iterations": iterations,
        "learning_rate": 1.0,
        "l2": 1e-4,
        "evaluation": (
            "nested: test family held out; iterations and configuration "
            f"selected on {N_VALIDATION_FAMILIES} other validation families"
        ),
        "heldout_accuracy": evaluation["summary"]["selected"]["test_accuracy"],
        "heldout_recall_by_label": evaluation["summary"]["selected"]["recall_by_label"],
        "heldout_by_configuration": evaluation["summary"],
        "folds": evaluation["folds"],
        "synthetic_majority_baseline": round(majority, 4),
    }
    model = _fit(train, iterations)
    info["train_accuracy_synthetic"] = round(_acc(model, syn), 4)
    model.info = info
    model.save(args.out)
    print(json.dumps({k: v for k, v in info.items() if k != "folds"}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
