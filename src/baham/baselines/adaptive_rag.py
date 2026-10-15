"""Adaptive-RAG (Jeong et al., NAACL 2024, arXiv 2403.14403): ``adaptive_rag``.

This is the paper-faithful "Budgeted Retrieval" baseline defined in
``docs/BASELINES_PAPER_FAITHFUL_SPEC.md`` (section "Adaptive-RAG"). Every
mechanism below implements a named passage of the paper; every departure is
forced by the agent-memory setting and is listed here.

Mechanisms (paper passage -> code):

- §3.1 "Non Retrieval for QA", a = LLM(q): route **A** -> ``step_context``
  returns no memory block.
- §3.1 "Single-step Approach for QA", d = Retriever(q; D), a = LLM(q, d):
  route **B** -> one BM25 retrieval of the top-k memory documents, packed
  within the regime's token cap (``_single_step``).
- §3.1 "Multi-step Approach for QA", a_i = LLM(q, d_i, c_i),
  d_i = Retriever(q, c_i; D), implemented with IRCoT (§4.4, App. A.2 item 6;
  Trivedi et al. 2023 §3.1): route **C** -> retrieve with the query, then a
  charged reasoning call writes ONE next chain-of-thought sentence, which is
  the next retrieval query; stop when the sentence states the answer
  ("answer is", IRCoT's termination string) or at the maximum step count
  (``_multi_step``).
- §3.2 "Query Complexity Assessment", o = Classifier(q): a trained classifier
  predicts A/B/C from the query (``adaptive_rag_classifier``).
- §4.4 "we use the BM25 retriever": ``BM25Index`` (Okapi BM25, k1 = 1.5,
  b = 0.75 per the spec; Lucene/Elasticsearch IDF, the retriever IRCoT used).
- §3.1 generator input: the generator sees the query and the retrieved
  documents only -> ``build_messages`` keeps system prompt + task + latest
  observation + the current step turn (which carries the retrieved documents).

Departures, each forced by the setting:

1. **Documents are agent observations, not Wikipedia passages.** One document
   per past (action, args, observation) record. Exact repeats are stored once
   (the legacy BR indexed WORKING/EPISODIC twins; fidelity audit). A document
   larger than the token cap is truncated to fit when packed, so it is never
   silently unretrievable (audit: ~18% of legacy BR items were).
2. **The query is "task goal + latest observation".** An agent step has no
   question; the goal plus what the agent just observed is its information need.
   The latest observation's own document is excluded from retrieval because it
   is already in the generator's context verbatim.
3. **Token cap and k come from the budget regime** (``agent.budget``):
   ``max_retrievals_per_step`` is k per retrieval, ``max_context_tokens`` caps the
   packed memory block (the paper retrieves a fixed number of passages with no
   token budget).
4. **Multi-step iteration cap = 3** (the paper gives no number; IRCoT uses 8).
   No reasoning call follows the final permitted retrieval, because its
   sentence could neither trigger a retrieval nor change the collected set.
   The reasoning call sees the query, the collected documents (within the cap)
   and the sentences so far, as IRCoT's reason step does.
5. **The final answer is not produced by the reasoning chain.** In IRCoT the
   chain can end with the answer; here the generator is the acting agent, which
   receives the collected documents (§3.1 footnote 1 allows c_i to include
   "none, some, or all" of the previous documents and answers; we pass the
   documents, not the reasoning sentences).
6. **Retrieval over an empty corpus is skipped.** On a step whose corpus is
   empty (e.g. step 1), routes B/C are recorded as predicted but no retrieval or
   reasoning call is made: there is nothing to retrieve.
7. **The classifier is not an LLM** (multinomial logistic regression instead of
   T5-Large), trained on synthetic live-format forex episodes disjoint from
   T1–T18 (``adaptive_rag_training``; see ``adaptive_rag_classifier``). It
   makes no LLM call, so it adds no tokens.

``BudgetedRetrievalPolicy`` (``budgeted_retrieval``) is RAG (Lewis et al. 2020)
on the same document store, retriever, packing and generator context: strategy
B on every step, with no classifier, no route A and no IRCoT. Its docstring
lists its own departures. Both policies share ``RetrievalMemoryPolicy``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..costing import count_tokens
from . import BaselinePolicy

if TYPE_CHECKING:
    from ..agents.base import AgentStepLog, RealMemoryAgent

ROUTES = ("A", "B", "C")
DEFAULT_MAX_ITERATIONS = 3
REASONING_ROLE = "arag_reasoning"
# IRCoT §3.1 stops "when the generated CoT sentence contains 'answer is:'".
TERMINATION_MARKER = "answer is"
TRUNCATION_MARK = " ..."

_TERM_RE = re.compile(r"\w+(?:\.\w+)*", re.UNICODE)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def bm25_terms(text: str) -> list[str]:
    """Lower-cased word terms (decimals kept whole, ``EUR_USD`` kept whole).

    Approximates the Elasticsearch standard analyzer used by IRCoT's BM25
    retriever (Adaptive-RAG §4.4 reuses it): no stemming, no stop words.
    """
    return _TERM_RE.findall((text or "").lower())


class BM25Index:
    """Okapi BM25 retriever (Adaptive-RAG §4.4: "we use the BM25 retriever").

    score(q, d) = sum over unique query terms t present in d of
    idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl)),
    with idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)) (the non-negative
    Lucene/Elasticsearch form). k1 = 1.5 and b = 0.75 as fixed by the spec.
    Implemented in-repo; no dependency.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._order: list[str] = []

    def __len__(self) -> int:
        return len(self._order)

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._tf:
            return
        terms = bm25_terms(text)
        tf = Counter(terms)
        self._tf[doc_id] = tf
        self._len[doc_id] = len(terms)
        self._df.update(tf.keys())
        self._order.append(doc_id)

    def idf(self, term: str) -> float:
        n = self._df.get(term, 0)
        big_n = len(self._order)
        return math.log(1.0 + (big_n - n + 0.5) / (n + 0.5))

    def score(self, query: str, doc_id: str) -> float:
        tf = self._tf[doc_id]
        avgdl = (sum(self._len.values()) / len(self._len)) if self._len else 0.0
        norm = 1.0 - self.b + self.b * (self._len[doc_id] / avgdl if avgdl else 0.0)
        total = 0.0
        for term in set(bm25_terms(query)):
            f = tf.get(term, 0)
            if not f:
                continue
            total += self.idf(term) * f * (self.k1 + 1.0) / (f + self.k1 * norm)
        return total

    def rank(self, query: str, *, exclude: set[str] | None = None) -> list[str]:
        """All matching documents (score > 0), best first; ties keep insertion order."""
        exclude = exclude or set()
        scored = [
            (self.score(query, d), -i, d)
            for i, d in enumerate(self._order)
            if d not in exclude
        ]
        return [d for s, _, d in sorted(scored, reverse=True) if s > 0.0]

    def top(self, query: str, k: int, *, exclude: set[str] | None = None) -> list[str]:
        return self.rank(query, exclude=exclude)[: max(0, int(k))]


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Longest prefix of ``text`` (plus a truncation mark) within ``max_tokens``."""
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid] + TRUNCATION_MARK) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + TRUNCATION_MARK if lo else ""


def pack_documents(
    ordered_ids: list[str], texts: dict[str, str], cap: int
) -> tuple[str, list[str]]:
    """Pack documents in the given order into one block of at most ``cap`` tokens.

    A document that alone exceeds the cap is truncated to fit (never silently
    unretrievable). A later document that no longer fits in the remaining
    space is skipped and the next one tried.
    """
    lines: list[str] = []
    ids: list[str] = []
    for doc_id in ordered_ids:
        if doc_id in ids:
            continue
        line = truncate_to_tokens(f"[{doc_id}] {texts[doc_id]}", cap)
        if not line:
            continue
        candidate = "\n".join(lines + [line])
        if count_tokens(candidate) <= cap:
            lines.append(line)
            ids.append(doc_id)
    return "\n".join(lines), ids


def first_sentence(text: str) -> str:
    """IRCoT keeps only the first generated sentence of each reason step (§3.1)."""
    text = " ".join((text or "").strip().split())
    if not text:
        return ""
    return _SENTENCE_END_RE.split(text, maxsplit=1)[0].strip()


def sentence_terminates(sentence: str) -> bool:
    """IRCoT's stop test: the CoT sentence contains "answer is" (§3.1)."""
    return TERMINATION_MARKER in (sentence or "").lower()


REASONING_SYSTEM_PROMPT = (
    "You are the reasoning step of interleaved retrieval chain-of-thought "
    "(IRCoT) for an agent. Given the agent's current query, the memory "
    "documents retrieved so far, and the reasoning so far, write exactly ONE "
    "next sentence of reasoning: what the documents establish and what "
    "information is still missing. Name the missing information concretely, "
    "because your sentence is used as the next retrieval query. If the "
    "documents already contain the information the agent needs, write one "
    "sentence that contains 'So the answer is:' followed by that information. "
    "Output only the sentence."
)


@dataclass
class MemoryDocument:
    """One past (action, args, observation) record (spec: memory documents)."""

    doc_id: str
    step: int
    action: str
    args: dict[str, Any]
    observation: str
    text: str


@dataclass
class StepTrace:
    step: int
    route: str
    iterations: int = 0
    reasoning_calls: int = 0
    doc_ids: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    memory_tokens: int = 0
    empty_corpus: bool = False


def document_text(
    step: int, action: str, args: dict[str, Any], observation: str
) -> str:
    """The text of one memory document (shared with classifier training data)."""
    args_text = json.dumps(args or {}, sort_keys=True, default=str)
    return f"step {step} {action} {args_text} -> {observation or ''}"


def record_key(action: str, args: dict[str, Any], observation: str) -> str:
    """Identity of a record for exact-repeat deduplication (step excluded)."""
    return _record_key(action, args, observation)


def _record_key(action: str, args: dict[str, Any], observation: str) -> str:
    return json.dumps(
        [action, args, observation], sort_keys=True, ensure_ascii=False, default=str
    )


class RetrievalMemoryPolicy(BaselinePolicy):
    """Shared retrieval memory for ``adaptive_rag`` and ``budgeted_retrieval``.

    Owns the memory documents (one per (action, args, observation) record,
    exact repeats stored once), the in-repo BM25 retriever (Adaptive-RAG §4.4),
    cap-bounded packing with truncation of oversize documents, the step query
    (goal + latest observation) and the generator context (Adaptive-RAG §3.1;
    RAG, Lewis et al. 2020 §2.1: the generator is conditioned on the input and
    the retrieved documents only). Subclasses decide which strategy each step
    runs in ``step_context``.
    """

    policy_name = "retrieval"
    doc_prefix = "mem"

    def __init__(self, k1: float = 1.5, b: float = 0.75, **_ignored: Any) -> None:
        self.index = BM25Index(k1=k1, b=b)
        self.documents: dict[str, MemoryDocument] = {}
        self._key_to_id: dict[str, str] = {}
        self._latest_observation = ""
        self._current_step = 0
        self._in_context: set[str] = set()
        self.duplicates_skipped = 0
        self.traces: list[StepTrace] = []

    # -- prompt -----------------------------------------------------------------

    def system_prompt_addendum(self) -> str:
        """States the generator input (§3.1) so the model is not misled about its context."""
        return (
            "Context policy: earlier turns of this conversation are not shown. You "
            "see the goal, the latest tool result, and documents retrieved from "
            "your earlier tool results under 'Retrieved memory' (when any are "
            "retrieved)."
        )

    # -- memory documents -------------------------------------------------------

    def on_observation(
        self,
        agent: RealMemoryAgent,
        step: int,
        action: str,
        args: dict[str, Any],
        observation: str,
        thought: str,
    ) -> None:
        """Add one memory document per (action, args, observation); exact repeats once."""
        key = _record_key(action, dict(args or {}), observation or "")
        self._latest_observation = observation or ""
        if key in self._key_to_id:
            self.duplicates_skipped += 1
            return
        doc_id = f"{self.doc_prefix}-{len(self.documents) + 1}"
        text = document_text(step, action, args or {}, observation or "")
        self.documents[doc_id] = MemoryDocument(
            doc_id, step, action, dict(args or {}), observation or "", text
        )
        self._key_to_id[key] = doc_id
        self.index.add(doc_id, text)

    # -- query and single-step retrieval --------------------------------------------

    def query_for(self, agent: RealMemoryAgent, logs: list[AgentStepLog]) -> str:
        """Departure 2: query = task goal + the latest observation the agent saw."""
        latest = logs[-1].observation if logs else self._latest_observation
        return f"{agent.goal}\n{latest}".strip()

    def _texts(self) -> dict[str, str]:
        return {d: doc.text for d, doc in self.documents.items()}

    def _excluded(self) -> set[str]:
        """The document already in the generator's context verbatim (departure 2)."""
        return set(self._in_context)

    def _begin_step(self, step: int, logs: list[AgentStepLog]) -> None:
        self._current_step = step
        self._in_context = set()
        if logs:
            last = logs[-1]
            key = _record_key(
                last.action, dict(last.args or {}), last.observation or ""
            )
            doc_id = self._key_to_id.get(key)
            if doc_id:
                self._in_context.add(doc_id)

    def _has_corpus(self) -> bool:
        return bool(set(self.documents) - self._excluded())

    def _single_step(self, query: str, k: int, cap: int) -> tuple[str, list[str]]:
        """§3.1 single-step: d = Retriever(q; D); top-k BM25 packed within the cap."""
        ranked = self.index.top(query, k, exclude=self._excluded())
        return pack_documents(ranked, self._texts(), cap)

    @staticmethod
    def _limits(agent: RealMemoryAgent) -> tuple[int, int]:
        """Departure 3: k and the token cap come from the budget regime."""
        return (
            int(agent.budget.max_retrievals_per_step),
            int(agent.budget.max_context_tokens),
        )

    # -- generator context --------------------------------------------------------

    def build_messages(
        self, agent: RealMemoryAgent, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """§3.1 generator input: the query and the retrieved documents only.

        Returns [system, goal, latest observation turn (if the turn before the
        current step turn is a user turn: a tool result, an internal action
        result or a harness message), current step turn (holding the retrieved
        documents), plus any parse-retry exchange inside the current step].
        Earlier turns, including earlier retrieved-memory blocks, are dropped.
        """
        if len(messages) <= 2:
            return list(messages)
        idx = None
        for prefix in (f"Step {self._current_step}/", "Step "):
            for i in range(len(messages) - 1, 1, -1):
                msg = messages[i]
                if msg.get("role") == "user" and str(msg.get("content", "")).startswith(
                    prefix
                ):
                    idx = i
                    break
            if idx is not None:
                break
        if idx is None:
            return list(messages[:2]) + [messages[-1]]
        out = [messages[0], messages[1]]
        if idx - 1 >= 2 and messages[idx - 1].get("role") == "user":
            out.append(messages[idx - 1])
        out.extend(messages[idx:])
        return out

    # -- reporting ---------------------------------------------------------------

    def _step_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "step": t.step,
                "route": t.route,
                "retrievals": t.iterations,
                "reasoning_calls": t.reasoning_calls,
                "doc_ids": list(t.doc_ids),
                "docs": len(t.doc_ids),
                "memory_tokens": t.memory_tokens,
                "sentences": list(t.sentences),
                "empty_corpus": t.empty_corpus,
            }
            for t in self.traces
        ]

    def metadata(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "retrievals": sum(t.iterations for t in self.traces),
            "docs_retrieved": sum(len(t.doc_ids) for t in self.traces),
            "memory_documents": len(self.documents),
            "duplicates_skipped": self.duplicates_skipped,
            "empty_corpus_steps": sum(1 for t in self.traces if t.empty_corpus),
            "steps": self._step_rows(),
        }


class AdaptiveRAGPolicy(RetrievalMemoryPolicy):
    """Adaptive-RAG as an agent-memory policy (Jeong et al. 2024, §3).

    Per step: build the query (departure 2), classify it (§3.2), and run the
    selected strategy (§3.1): A no retrieval, B single-step BM25, C IRCoT
    multi-step. Memory is reached only through retrieval; ``build_messages``
    drops the transcript (§3.1 generator input).
    """

    policy_name = "adaptive_rag"
    doc_prefix = "arag"

    def __init__(
        self,
        classifier: Any = None,
        classifier_path: str | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        k1: float = 1.5,
        b: float = 0.75,
        **_ignored: Any,
    ) -> None:
        super().__init__(k1=k1, b=b)
        if classifier is None:
            from .adaptive_rag_classifier import QueryComplexityClassifier

            classifier = (
                QueryComplexityClassifier.load(classifier_path)
                if classifier_path
                else QueryComplexityClassifier.load_default()
            )
        self.classifier = classifier
        self.max_iterations = max(1, int(max_iterations))

    def system_prompt_addendum(self) -> str:
        """States the §3.1 generator input so the model is not misled about its context."""
        return (
            "Context policy (Adaptive-RAG): earlier turns of this conversation are "
            "not shown. You see the goal, the latest tool result, and, when the "
            "retriever judges it necessary, documents retrieved from your earlier "
            "tool results under 'Retrieved memory'."
        )

    def _reason(
        self,
        agent: RealMemoryAgent,
        query: str,
        block: str,
        sentences: list[str],
    ) -> str:
        """IRCoT reason step (Trivedi et al. §3.1): one charged CoT sentence."""
        so_far = " ".join(sentences) if sentences else "(none)"
        messages = [
            {"role": "system", "content": REASONING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Query:\n{query}\n\nRetrieved documents:\n"
                    f"{block or '(none)'}\n\nReasoning so far:\n{so_far}\n\n"
                    "Next sentence:"
                ),
            },
        ]
        return first_sentence(agent.aux_llm(messages, role=REASONING_ROLE))

    def _multi_step(
        self, agent: RealMemoryAgent, query: str, k: int, cap: int, trace: StepTrace
    ) -> tuple[str, list[str]]:
        """§3.1 multi-step via IRCoT: retrieve, reason, use the sentence as next query.

        Iteration i retrieves top-k with the current query and adds them to the
        collected set (a set union, so a document is never collected twice); a
        reasoning call then writes one sentence. Stop when the sentence
        contains "answer is" or after ``max_iterations`` retrievals.
        """
        texts = self._texts()
        excluded = self._excluded()
        collected: list[str] = []
        current = query
        for iteration in range(1, self.max_iterations + 1):
            for doc_id in self.index.top(current, k, exclude=excluded):
                if doc_id not in collected:
                    collected.append(doc_id)
            trace.iterations = iteration
            if iteration == self.max_iterations:
                break
            block, _ = pack_documents(collected, texts, cap)
            sentence = self._reason(agent, query, block, trace.sentences)
            trace.reasoning_calls += 1
            trace.sentences.append(sentence)
            if not sentence or sentence_terminates(sentence):
                break
            current = sentence
        return pack_documents(collected, texts, cap)

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """§3: classify the step's query (§3.2), then run strategy A, B or C (§3.1)."""
        self._begin_step(step, logs)
        query = self.query_for(agent, logs)
        route = str(self.classifier.predict(query))
        if route not in ROUTES:
            raise ValueError(f"classifier returned unknown route {route!r}")
        trace = StepTrace(step=step, route=route)
        self.traces.append(trace)
        if route == "A":
            return "", []
        if not self._has_corpus():
            trace.empty_corpus = True
            return "", []
        k, cap = self._limits(agent)
        if route == "B":
            trace.iterations = 1
            text, ids = self._single_step(query, k, cap)
        else:
            text, ids = self._multi_step(agent, query, k, cap, trace)
        trace.doc_ids = list(ids)
        trace.memory_tokens = count_tokens(text)
        return text, ids

    def metadata(self) -> dict[str, Any]:
        """Per-episode routing counts (§3.2), iterations (§3.1) and retrieval totals."""
        out = super().metadata()
        out.update(
            {
                "route_counts": {
                    r: sum(1 for t in self.traces if t.route == r) for r in ROUTES
                },
                "iterations_used": out["retrievals"],
                "reasoning_calls": sum(t.reasoning_calls for t in self.traces),
                "classifier": getattr(self.classifier, "describe", lambda: {})(),
            }
        )
        return out


class BudgetedRetrievalPolicy(RetrievalMemoryPolicy):
    """Budgeted Retrieval: RAG (Lewis et al., NeurIPS 2020) under the token budget.

    Paper passages implemented:

    - RAG §2.1 (RAG-Sequence / RAG-Token): for EVERY input x the retriever
      returns the top-k documents z ~ p_eta(z|x) and the generator is
      conditioned on x and those documents. There is no retrieve-or-not
      decision and no iteration. -> ``step_context`` runs one top-k retrieval
      on every step (Adaptive-RAG's single-step strategy B, applied
      unconditionally: no classifier, no route A, no IRCoT).
    - RAG §2.1 generator input -> the same ``build_messages`` as Adaptive-RAG:
      system, goal, latest observation turn, current step turn; no transcript.

    Departures (forced by the setting):

    1. **Retriever: BM25, not dense DPR (RAG §2.2).** DPR needs a trained
       bi-encoder and a vector index; this uses the sparse BM25 retriever that
       Adaptive-RAG uses (§4.4), so ``budgeted_retrieval`` and ``adaptive_rag``
       differ only in the routing decision.
    2. **Frozen generator, concatenated documents.** RAG fine-tunes the
       generator and query encoder jointly (§2.4) and marginalises over
       documents; here the acting LLM is frozen and reads the retrieved
       documents together in one prompt.
    3. **k and the token cap come from the budget regime** (RAG uses k = 5 or
       10 with no token budget). Oversize documents are truncated to fit.
    4. Documents, dedup, query and empty-corpus handling are shared with
       ``AdaptiveRAGPolicy`` (its departures 1, 2 and 6).
    """

    policy_name = "budgeted_retrieval"
    doc_prefix = "br"

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """RAG §2.1: retrieve top-k for every input; condition the generator on them."""
        self._begin_step(step, logs)
        query = self.query_for(agent, logs)
        trace = StepTrace(step=step, route="B")
        self.traces.append(trace)
        if not self._has_corpus():
            trace.empty_corpus = True
            return "", []
        k, cap = self._limits(agent)
        trace.iterations = 1
        text, ids = self._single_step(query, k, cap)
        trace.doc_ids = list(ids)
        trace.memory_tokens = count_tokens(text)
        return text, ids
