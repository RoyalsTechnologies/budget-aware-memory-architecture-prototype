"""Adaptive-RAG query-complexity classifier (Jeong et al. 2024, §3.2).

§3.2 "Query Complexity Assessment": a smaller model o = Classifier(q) predicts
A (no retrieval), B (single-step) or C (multi-step). §3.2 "Training Strategy":
labels are built automatically from the outcomes of the three strategies:

1. if the non-retrieval strategy answers correctly the label is A;
2. if several strategies are correct, the simplest one wins (A over B over C);
3. queries no strategy answers are labelled by the dataset's inductive bias:
   B for single-hop data, C for multi-hop data.

The classifier is trained with cross-entropy (§3.2); the checkpoint is chosen
on validation performance (§4.4, "the epoch that shows the best performance
on the validation set").

Departures (forced by the setting, docs/BASELINES_PAPER_FAITHFUL_SPEC.md):

- **Capacity.** Multinomial logistic regression over hashed word unigram and
  bigram features, instead of T5-Large (770M). Fine-tuning any T5 checkpoint
  (T5-Large or T5-small) would require downloading pretrained weights, which
  needs the user's consent and was not given, so no pretrained model is used.
  Inference is pure Python; training uses numpy.
- **"Correct" means "the needed facts are in the generator's context".** Our
  steps have no gold answer string; a strategy is counted successful when the
  generator's context (the no-retrieval context for A; that context plus the
  packed documents for B/C) contains every fact the step needs.
- **Query.** The classifier sees ``classifier_query``: the step position
  "Step t/T" exactly as every architecture's step prompt shows it, then the
  live step query (goal + the agent's last stated thought + latest
  observation), because an agent step has no question. The n-gram features
  collapse digits, so explicit step-position features (``position_features``:
  steps remaining, horizon fraction, steps until a refused finish is
  accepted) keep the position informative.
- **Simulated reasoning for labelling.** Running an LLM to label thousands of
  steps is impractical and nondeterministic, so the IRCoT reasoning sentence
  is simulated deterministically when building labels: the next query is the
  query terms not yet found in any collected document (the "what is still
  missing" part of a reasoning sentence) expanded with the new terms of the
  top document just retrieved (the "bridge" a reasoning sentence names); the
  chain stops when no query term is missing or after 3 retrievals, and the
  collected passages are packed newest-first, as live. The live policy uses
  the real charged LLM reasoning call.
- **Inductive bias by fact count.** Our training data has no single-hop vs
  multi-hop dataset split, so the fallback uses the step's own structure: B if
  the step needs one fact, C if it needs several.
- **Training data (§4.4: same datasets as the test queries, disjoint).** The
  committed model is trained on synthetic live-format forex episodes
  (``adaptive_rag_training``) whose goals, instruments, settings, values and
  rules are disjoint from the T1–T18 evaluation goals (enforced by
  ``tests/test_adaptive_rag_training.py``); the store-simulator steps
  (``examples_from_task``) are an optional additional source, reported
  separately by ``scripts/train_adaptive_rag_classifier.py``. Synthetic
  episodes are a stand-in for a real training split of the live task
  distribution, which does not exist.
- **Labelling regime.** Labels are built under the balanced budget (k = 3,
  cap 130 tokens); one classifier serves every regime, as the paper's single
  classifier serves every dataset.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

LABELS = ("A", "B", "C")
DEFAULT_N_FEATURES = 4096
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "adaptive_rag_classifier.json"

_WORD_RE = re.compile(r"[a-z0-9]+")


_STEP_RE = re.compile(r"^\s*Step (\d+)/(\d+)")
_FLOOR_RE = re.compile(r"accepted from step (\d+) of (\d+)\. This is step (\d+)")


def _bucket(value: int, edges: Sequence[tuple[int, str]]) -> str:
    for upper, name in edges:
        if value <= upper:
            return name
    return f">{edges[-1][0]}"


def position_features(text: str) -> list[str]:
    """Step-position features read from the classifier query.

    The n-gram features collapse digits, so "Step 39/45" and "Step 5/45" (or
    two horizon-floor refusals naming different steps) would look identical.
    These features keep the position informative: steps remaining to the
    step cap (T - t), the fraction of the horizon used, and, when the latest
    observation is the strict harness's refusal ("the final report is accepted
    from step F of T"), the steps until finishing is accepted (F - t).
    A T5 reader would read these numbers directly; the linear model needs
    them made explicit (capacity departure).
    """
    out: list[str] = []
    step = _STEP_RE.search(text or "")
    if not step:
        return out
    t, total = int(step.group(1)), max(1, int(step.group(2)))
    remaining = total - t
    out.append(
        "pos:remaining="
        + _bucket(
            remaining,
            ((0, "0"), (1, "1"), (3, "2-3"), (6, "4-6"), (12, "7-12"), (25, "13-25")),
        )
    )
    out.append(f"pos:frac={min(9, int(10 * t / total))}")
    floor = _FLOOR_RE.search(text or "")
    if floor:
        gap = int(floor.group(1)) - t
        out.append(
            "pos:floor_gap="
            + _bucket(gap, ((0, "<=0"), (1, "1"), (3, "2-3"), (10, "4-10")))
        )
    return out


def _features(text: str, n_features: int) -> dict[int, float]:
    """Hashed unigram + bigram features (sublinear tf, L2-normalised) plus
    unit-valued step-position features (``position_features``).

    Digit-only tokens map to one placeholder in the n-grams so prices and ids
    do not dominate; the position features carry the numbers that matter.
    """
    words = ["0" if w.isdigit() else w for w in _WORD_RE.findall((text or "").lower())]
    grams = [f"u:{w}" for w in words] + [f"b:{a} {b}" for a, b in zip(words, words[1:])]
    counts: dict[int, float] = {}
    for g in grams:
        h = zlib.crc32(g.encode("utf-8")) % n_features
        counts[h] = counts.get(h, 0.0) + 1.0
    feats = {h: 1.0 + math.log(c) for h, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    out = {h: v / norm for h, v in feats.items()}
    for name in position_features(text):
        h = zlib.crc32(name.encode("utf-8")) % n_features
        out[h] = out.get(h, 0.0) + 1.0
    return out


class QueryComplexityClassifier:
    """o = Classifier(q) in {A, B, C} (Adaptive-RAG §3.2).

    Multinomial logistic regression over hashed n-gram features (departure:
    capacity). ``predict`` is pure Python; ``fit`` uses numpy.
    """

    def __init__(
        self,
        weights: Sequence[Sequence[float]],
        bias: Sequence[float],
        *,
        n_features: int = DEFAULT_N_FEATURES,
        info: dict[str, Any] | None = None,
    ) -> None:
        if len(weights) != len(LABELS) or len(bias) != len(LABELS):
            raise ValueError("expected one weight row and one bias per label")
        self.weights = [list(map(float, row)) for row in weights]
        self.bias = [float(b) for b in bias]
        self.n_features = int(n_features)
        self.info = dict(info or {})
        self.source = ""

    # -- inference -------------------------------------------------------------

    def predict_proba(self, query: str) -> dict[str, float]:
        feats = _features(query, self.n_features)
        logits = [
            self.bias[c] + sum(self.weights[c][h] * v for h, v in feats.items())
            for c in range(len(LABELS))
        ]
        top = max(logits)
        exps = [math.exp(z - top) for z in logits]
        total = sum(exps)
        return {label: e / total for label, e in zip(LABELS, exps)}

    def predict(self, query: str) -> str:
        proba = self.predict_proba(query)
        return max(LABELS, key=lambda label: (proba[label], -LABELS.index(label)))

    def describe(self) -> dict[str, Any]:
        return {
            "model": "multinomial_logistic_regression_hashed_ngrams",
            "n_features": self.n_features,
            "source": self.source,
            **{k: v for k, v in self.info.items() if k in ("trained_on", "version")},
        }

    # -- training (§3.2: cross-entropy) ---------------------------------------------

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        labels: Sequence[str],
        *,
        n_features: int = DEFAULT_N_FEATURES,
        iterations: int = 300,
        learning_rate: float = 1.0,
        l2: float = 1e-4,
        info: dict[str, Any] | None = None,
    ) -> "QueryComplexityClassifier":
        """Full-batch gradient descent on L2-regularised cross-entropy (numpy)."""
        return cls.fit_checkpoints(
            texts,
            labels,
            checkpoints=[iterations],
            n_features=n_features,
            learning_rate=learning_rate,
            l2=l2,
            info=info,
        )[int(iterations)]

    @classmethod
    def fit_checkpoints(
        cls,
        texts: Sequence[str],
        labels: Sequence[str],
        *,
        checkpoints: Sequence[int],
        n_features: int = DEFAULT_N_FEATURES,
        learning_rate: float = 1.0,
        l2: float = 1e-4,
        info: dict[str, Any] | None = None,
    ) -> dict[int, "QueryComplexityClassifier"]:
        """One training run, snapshotted after each iteration count in ``checkpoints``.

        Used for checkpoint selection on validation data (§4.4: the epoch with
        the best validation performance).
        """
        import numpy as np

        x = _matrix(texts, n_features)
        y = np.array([LABELS.index(label) for label in labels])
        onehot = np.eye(len(LABELS), dtype=np.float32)[y]
        w = np.zeros((len(LABELS), n_features), dtype=np.float32)
        b = np.zeros(len(LABELS), dtype=np.float32)
        n = max(1, len(texts))
        wanted = sorted({int(c) for c in checkpoints})
        out: dict[int, QueryComplexityClassifier] = {}
        for it in range(1, wanted[-1] + 1):
            z = x @ w.T + b
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            grad = (p - onehot) / n
            w -= learning_rate * (grad.T @ x + l2 * w)
            b -= learning_rate * grad.sum(axis=0)
            if it in wanted:
                out[it] = cls(
                    w.astype(float).tolist(),
                    b.astype(float).tolist(),
                    n_features=n_features,
                    info=info,
                )
        return out

    # -- persistence -----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": list(LABELS),
            "n_features": self.n_features,
            "bias": [round(v, 6) for v in self.bias],
            "weights": [[round(v, 6) for v in row] for row in self.weights],
            "info": self.info,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "QueryComplexityClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if list(data.get("labels", [])) != list(LABELS):
            raise ValueError(f"{path}: labels must be {LABELS}")
        model = cls(
            data["weights"],
            data["bias"],
            n_features=int(data["n_features"]),
            info=data.get("info") or {},
        )
        model.source = str(path)
        return model

    @classmethod
    def load_default(cls) -> "QueryComplexityClassifier":
        """The committed weights (scripts/train_adaptive_rag_classifier.py)."""
        return cls.load(DEFAULT_PATH)


def _matrix(texts: Iterable[str], n_features: int) -> Any:
    import numpy as np

    rows = list(texts)
    x = np.zeros((len(rows), n_features), dtype=np.float32)
    for i, text in enumerate(rows):
        for h, v in _features(text, n_features).items():
            x[i, h] = v
    return x


# -- automatic label construction (§3.2 "Training Strategy") ---------------------


@dataclass
class LabelOutcome:
    """Which strategies reach the needed facts, and the resulting label."""

    label: str
    source: str  # "A", "B", "C" or "fallback_B" / "fallback_C"
    a_ok: bool
    b_ok: bool
    c_ok: bool
    c_iterations: int = 0


def _contains_all(text: str, facts: Sequence[str]) -> bool:
    low = (text or "").lower()
    return all(f.lower() in low for f in facts)


def simulated_multi_step(
    query: str,
    documents: dict[str, str],
    k: int,
    cap: int,
    max_iterations: int = 3,
    *,
    index: Any = None,
    exclude: set[str] | None = None,
) -> tuple[str, list[str], int]:
    """Deterministic IRCoT stand-in used only for labelling (departure above).

    Mirrors ``AdaptiveRAGPolicy._multi_step`` except that the reasoning
    sentence is simulated: iteration i retrieves top-k passages for the
    current query; the simulated sentence is the original query's terms that
    no collected passage contains yet ("still missing ...") plus the terms of
    the top passage this iteration newly retrieved that are not in the query
    (the "bridge" it just learned); it becomes the next query. Stops when no
    query term is missing or after ``max_iterations`` retrievals. The
    collected set is packed newest-first within ``cap``, as live.
    """
    from .adaptive_rag import BM25Index, bm25_terms, newest_first, pack_documents

    if index is None:
        index = BM25Index()
        for doc_id, text in documents.items():
            index.add(doc_id, text)
    query_terms = list(dict.fromkeys(bm25_terms(query)))
    hits: list[list[str]] = []
    collected: set[str] = set()
    current = query
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        top = index.top(current, k, exclude=exclude)
        new_ids = [d for d in top if d not in collected]
        hits.append(top)
        collected.update(top)
        if iteration == max_iterations:
            break
        found: set[str] = set()
        for doc_id in collected:
            found.update(bm25_terms(documents[doc_id]))
        missing = [t for t in query_terms if t not in found]
        if not missing:
            break
        bridge = (
            [
                t
                for t in dict.fromkeys(bm25_terms(documents[new_ids[0]]))
                if t not in query_terms
            ]
            if new_ids
            else []
        )
        current = " ".join(missing + bridge)
    block, ids = pack_documents(newest_first(hits), documents, cap)
    return block, ids, iterations


def build_label(
    query: str,
    context: str,
    documents: dict[str, str],
    needed_facts: Sequence[str],
    *,
    k: int = 3,
    cap: int = 130,
    max_iterations: int = 3,
    index: Any = None,
    exclude: set[str] | None = None,
) -> LabelOutcome:
    """§3.2 automatic labelling: simplest successful strategy, else inductive bias.

    ``context`` is what the generator sees without retrieval (live: goal +
    last thought + latest observation, i.e. the query itself).

    A: the needed facts are already in ``context`` (no retrieval).
    B: ``context`` plus one BM25 retrieval of top-k passages, packed within
       ``cap``, has them.
    C: ``context`` plus the (simulated) IRCoT multi-step retrieval, packed
       within ``cap``, has them.
    Otherwise: B if one fact is needed, C if several (inductive bias).
    """
    from .adaptive_rag import BM25Index, pack_documents

    facts = [f for f in needed_facts if f]
    if index is None:
        index = BM25Index()
        for doc_id, text in documents.items():
            index.add(doc_id, text)
    available = bool(set(documents) - set(exclude or ()))
    a_ok = _contains_all(context, facts)
    b_block, _ = pack_documents(index.top(query, k, exclude=exclude), documents, cap)
    b_ok = available and _contains_all(f"{context}\n{b_block}", facts)
    c_block, _, c_iters = simulated_multi_step(
        query, documents, k, cap, max_iterations, index=index, exclude=exclude
    )
    c_ok = available and _contains_all(f"{context}\n{c_block}", facts)
    if a_ok:
        return LabelOutcome("A", "A", a_ok, b_ok, c_ok, c_iters)
    if b_ok:
        return LabelOutcome("B", "B", a_ok, b_ok, c_ok, c_iters)
    if c_ok:
        return LabelOutcome("C", "C", a_ok, b_ok, c_ok, c_iters)
    fallback = "B" if len(facts) <= 1 else "C"
    return LabelOutcome(fallback, f"fallback_{fallback}", a_ok, b_ok, c_ok, c_iters)


@dataclass
class TrainingExample:
    text: str
    label: str
    source: str
    task_id: str
    base_task_id: str
    seed: int
    kind: str  # "step" or "final"
    needed: list[str] = field(default_factory=list)


def examples_from_task(
    task: Any, *, k: int = 3, cap: int = 130, max_iterations: int = 3
) -> list[TrainingExample]:
    """Labelled (query, label) pairs from one store-simulator task.

    At step t the agent has seen observations o_1..o_{t-1}; the latest one,
    o_{t-1}, is in its context and the earlier ones are memory passages (split
    as live). The query is ``step_query(description, o_{t-1}, need_t)``: the
    step's need plays the role of the agent's stated intent. The step's needed
    facts are those of its required facts that an earlier observation
    introduced (a fact first revealed at step t comes from the environment,
    not memory). The final query needs ``final_required`` with o_n in context.
    """
    from .adaptive_rag import classifier_query, split_passages, step_query

    observations = [step.observation() for step in task.steps]
    base_id = task.id.split("__")[0]
    out: list[TrainingExample] = []

    def add(kind: str, situation: str, t: int, facts: list[str]) -> None:
        current = observations[t - 1] if t >= 1 else ""
        docs: dict[str, str] = {}
        for j in range(max(0, t - 1)):
            for n, text in enumerate(
                split_passages(j + 1, "observe", {}, observations[j], cap, k), 1
            ):
                docs[f"obs-{j + 1}.{n}"] = text
        query = step_query(task.description, current, situation)
        outcome = build_label(
            query, query, docs, facts, k=k, cap=cap, max_iterations=max_iterations
        )
        out.append(
            TrainingExample(
                classifier_query(
                    t + 1, len(observations) + 1, task.description, current, situation
                ),
                outcome.label,
                outcome.source,
                task.id,
                base_id,
                int(getattr(task, "seed", 0)),
                kind,
                list(facts),
            )
        )

    for t, step in enumerate(task.steps, 1):
        earlier = " ".join(observations[: t - 1]).lower()
        needed = [f for f in step.required_facts if f.lower() in earlier]
        add("step", step.need, t - 1, needed)
    add("final", task.query_for_final(), len(observations), list(task.final_required))
    return out
