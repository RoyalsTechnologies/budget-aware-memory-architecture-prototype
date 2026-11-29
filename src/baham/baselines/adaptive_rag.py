"""Adaptive-RAG (Jeong et al., NAACL 2024, arXiv 2403.14403) and RAG (Lewis et al. 2020).

``AdaptiveRAGPolicy`` (``adaptive_rag``) is the paper-faithful adaptive
retriever and ``BudgetedRetrievalPolicy`` (``budgeted_retrieval``) is RAG under
the token budget (docs/BASELINES_PAPER_FAITHFUL_SPEC.md). Both share
``RetrievalMemoryPolicy``: passages, BM25, packing, query and generator context.
Every mechanism implements a named passage; every departure is listed below.

Mechanisms (paper passage -> code):

- Adaptive-RAG §3.1 "Non Retrieval for QA", a = LLM(q): route **A** ->
  ``step_context`` returns no memory block.
- §3.1 "Single-step Approach for QA", d = Retriever(q; D), a = LLM(q, d):
  route **B** -> one BM25 retrieval of the top-k passages, packed within the
  regime's token cap (``_single_step``).
- §3.1 "Multi-step Approach for QA", a_i = LLM(q, d_i, c_i) with
  d_i = Retriever(q, c_i; D), implemented with IRCoT (§4.4, App. A.2 item 6;
  Trivedi et al. 2023 §3.1): route **C** -> retrieve top-k with the query; a
  charged reasoning call writes ONE next chain-of-thought sentence (only the
  first generated sentence is kept); that sentence is the next retrieval
  query; stop when the sentence contains IRCoT's "answer is:" or at the
  iteration cap (``_multi_step``).
- §3.2 "Query Complexity Assessment", o = Classifier(q): a trained classifier
  predicts A/B/C from the query (``adaptive_rag_classifier``).
- §4.4 "we use the BM25 retriever" (via Elasticsearch, as IRCoT): ``BM25Index``
  with the Lucene/Elasticsearch defaults k1 = 1.2, b = 0.75, Lucene IDF, and
  repeated query terms summed (one clause per occurrence).
- RAG §4 / DPR: the corpus is split into short passages ("disjoint 100-word
  chunks"): ``split_passages`` (departure 1).
- §3.1 generator input (and RAG §2.1): the generator is conditioned on the
  query and the retrieved passages only -> ``build_messages`` keeps system
  prompt + task + latest observation + the current step turn (which carries
  the retrieved passages). No transcript.

Departures, each forced by the setting:

1. **Passages are agent observations.** Each past (action, args, observation)
   record is split into passages, each prefixed with the "step N action args
   ->" header so it stays interpretable: one per top-level JSON record or item
   (the account object, each instrument price, each trade/position/scan
   result, consecutive candle windows), split further at JSON member
   boundaries only when an item exceeds the cap or about 100 words. Candle
   series, plain text and JSON cut by the harness's 4,000-character limit are
   chunked into windows of ``cap // k`` tokens or ~100 words (cut JSON by
   lines, which keeps each ``"key": value`` whole), so k windows pack
   together. No passage exceeds the cap and no fact is silently cut (a single
   JSON leaf larger than the cap is the only case truncated when packed).
   Exact repeat records are stored once.
2. **The query is "goal + last stated thought + latest observation".** An
   agent step has no question; the goal, the agent's last stated intent (the
   ``thought`` of its previous action) and what it just observed are its
   information need. The latest record's passages are excluded from retrieval
   because they are already in the generator's context verbatim.
3. **Token cap and k come from the budget regime** (``agent.budget``):
   ``max_retrievals_per_step`` is k per retrieval and ``max_context_tokens``
   caps the packed memory block (the papers use a fixed passage count and no
   token budget). Consequence (re-audit B1): at the strict and balanced
   budgets top-k is effectively top-1 for structured passages. With the
   approximate tokenizer (``approx:word_punct``, the default; see ``BAHAM_TOKENIZER``) a
   whole account / price / RSI passage counts about 80-115 of the 130
   balanced tokens (mock-MT5 payloads: account 98, each price 110, RSI 80),
   and strict (75 tokens, k = 2) splits items so one or two fragments fit.
   Only generous (210 tokens, k = 5) packs two structured passages; candle
   and text windows (``cap // k``) do pack k at every budget.
4. **Multi-step iteration cap = 3 and newest-first packing.** The paper gives
   no cap (IRCoT uses 8). IRCoT passes every collected paragraph (up to 15);
   under a token cap the collected set must be ordered before packing, and the
   passages retrieved by the newest reasoning sentence come first (they answer
   what the chain found still missing), then earlier iterations' passages in
   rank order. The reasoner at each iteration sees the passages collected so
   far in that order. Consequence (re-audit A2): because the cap usually
   holds one or two passages (see 3), a vague reasoning sentence can retrieve
   weakly related passages that displace the query's own best passage from
   the packed block; route C can then show the generator less relevant
   memory than route B would have. No reasoning call follows the final permitted retrieval,
   because its sentence could neither trigger a retrieval nor change the set.
5. **The final answer is not produced by the reasoning chain.** The generator
   is the acting agent, which receives the collected passages (§3.1 footnote
   1 allows c_i to hold "none, some, or all" of the previous documents and
   answers; we pass the documents, not the sentences).
6. **Retrieval over an empty corpus is skipped.** When nothing besides the
   in-context record exists, routes B/C are recorded but no retrieval or
   reasoning call is made.
7. **The classifier is not an LLM.** Its input is ``classifier_query``: the
   step position "Step t/T" (as every architecture's step prompt shows it)
   plus the step query; retrieval uses the step query alone. Multinomial
   logistic regression instead of T5-Large: fine-tuning any T5 checkpoint would require downloading model
   weights, which needs the user's consent and was not given. It is trained on
   synthetic live-format forex episodes disjoint from T1–T18
   (``adaptive_rag_training``) and makes no LLM call, so it adds no tokens.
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
TERMINATION_MARKER = "answer is:"
TRUNCATION_MARK = " ..."
# RAG §4: Wikipedia is split into "disjoint 100-word chunks".
PASSAGE_WORDS = 100
# Room kept for the "[arag-123.45] " id prefix that packing adds to a passage.
_ID_RESERVE = "[arag-999.999] "
_MIN_BODY_TOKENS = 16
# Envelope keys that carry no information on their own.
_TRIVIAL_ENVELOPE = {"broker"}

_TERM_RE = re.compile(r"\w+(?:\.\w+)*", re.UNICODE)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


# -- retriever ---------------------------------------------------------------------


def bm25_terms(text: str) -> list[str]:
    """Lower-cased word terms (decimals kept whole, ``EUR_USD`` kept whole).

    Approximates the Elasticsearch standard analyzer used by IRCoT's BM25
    retriever (Adaptive-RAG §4.4 reuses it): no stemming, no stop words.
    """
    return _TERM_RE.findall((text or "").lower())


class BM25Index:
    """Okapi BM25 as Lucene/Elasticsearch computes it (Adaptive-RAG §4.4).

    score(q, d) = sum over query term occurrences t (a repeated term is
    summed once per occurrence, as Lucene sums one clause per occurrence) of
    idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl)),
    with idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)). Defaults k1 = 1.2,
    b = 0.75 (Lucene/Elasticsearch). Implemented in-repo; no dependency.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._order: list[str] = []
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._tf

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._tf:
            return
        terms = bm25_terms(text)
        tf = Counter(terms)
        self._tf[doc_id] = tf
        self._len[doc_id] = len(terms)
        self._total_len += len(terms)
        self._df.update(tf.keys())
        self._order.append(doc_id)

    def idf(self, term: str) -> float:
        n = self._df.get(term, 0)
        return math.log(1.0 + (len(self._order) - n + 0.5) / (n + 0.5))

    def _scorer(self, query: str):
        qtf = Counter(bm25_terms(query))
        avgdl = self._total_len / len(self._order) if self._order else 0.0
        idf = {t: self.idf(t) for t in qtf}

        def score(doc_id: str) -> float:
            tf = self._tf[doc_id]
            norm = 1.0 - self.b + self.b * (self._len[doc_id] / avgdl if avgdl else 0.0)
            total = 0.0
            for term, f in tf.items():
                q = qtf.get(term)
                if q:
                    total += q * idf[term] * f * (self.k1 + 1.0) / (f + self.k1 * norm)
            return total

        return score

    def score(self, query: str, doc_id: str) -> float:
        return self._scorer(query)(doc_id)

    def rank(self, query: str, *, exclude: set[str] | None = None) -> list[str]:
        """All matching passages (score > 0), best first; ties keep insertion order."""
        exclude = exclude or set()
        score = self._scorer(query)
        scored = [
            (score(d), -i, d) for i, d in enumerate(self._order) if d not in exclude
        ]
        return [d for s, _, d in sorted(scored, reverse=True) if s > 0.0]

    def top(self, query: str, k: int, *, exclude: set[str] | None = None) -> list[str]:
        return self.rank(query, exclude=exclude)[: max(0, int(k))]


# -- passages ---------------------------------------------------------------------


def record_header(step: int, action: str, args: dict[str, Any]) -> str:
    args_text = json.dumps(args or {}, sort_keys=True, default=str)
    return f"step {step} {action} {args_text} ->"


def document_text(
    step: int, action: str, args: dict[str, Any], observation: str
) -> str:
    """The whole record as one text (header + observation)."""
    return f"{record_header(step, action, args)} {observation or ''}"


def _fits(text: str, budget: int) -> bool:
    return len(text.split()) <= PASSAGE_WORDS and count_tokens(text) <= budget


def _word_chunks(text: str, budget: int) -> list[str]:
    """~100-word chunks (RAG §4), each also within ``budget`` tokens."""
    out: list[str] = []
    current: list[str] = []
    for word in (text or "").split():
        trial = current + [word]
        if _fits(" ".join(trial), budget):
            current = trial
            continue
        if current:
            out.append(" ".join(current))
        current = [word]
    if current:
        out.append(" ".join(current))
    return out


def _split_list(items: list[Any], budget: int) -> list[str]:
    """Windows of consecutive items, each rendered as a JSON array within budget."""
    out: list[str] = []
    current: list[Any] = []
    for item in items:
        trial = current + [item]
        if _fits(json.dumps(trial), budget):
            current = trial
            continue
        if current:
            out.append(json.dumps(current))
            current = []
        if _fits(json.dumps([item]), budget):
            current = [item]
        elif isinstance(item, dict):
            out.extend(f"[{s}]" for s in _split_obj(item, budget - 2))
        else:
            out.extend(_word_chunks(json.dumps([item]), budget))
    if current:
        out.append(json.dumps(current))
    return out


def _split_obj(obj: dict[str, Any], budget: int) -> list[str]:
    """Split a JSON object at member boundaries into objects within budget.

    Nested objects and lists are split recursively and re-wrapped under their
    key, so every fragment keeps its ``"key": value`` form (a fact is never
    split across passages unless a single leaf exceeds the budget).
    """
    budget = max(budget, _MIN_BODY_TOKENS)
    out: list[str] = []
    current: dict[str, Any] = {}
    for key, value in obj.items():
        trial = {**current, key: value}
        if _fits(json.dumps(trial), budget):
            current = trial
            continue
        if current:
            out.append(json.dumps(current))
            current = {}
        if _fits(json.dumps({key: value}), budget):
            current = {key: value}
            continue
        wrap = "{" + json.dumps(key) + ": "
        inner = budget - count_tokens(wrap + "}")
        if isinstance(value, dict) and value:
            out.extend(f"{wrap}{s}}}" for s in _split_obj(value, inner))
        elif isinstance(value, list) and value:
            out.extend(f"{wrap}{s}}}" for s in _split_list(value, inner))
        else:
            out.append(json.dumps({key: value}))  # one oversize leaf
    if current:
        out.append(json.dumps(current))
    return out


def _is_record_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(v, dict) for v in value)
    )


def _line_chunks(text: str, budget: int) -> list[str]:
    """Consecutive lines grouped within budget (pretty-printed JSON keeps one
    ``"key": value`` member per line, so a fact is never split); an oversize
    line is word-chunked."""
    out: list[str] = []
    current: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        trial = current + [line]
        if _fits(" ".join(trial), budget):
            current = trial
            continue
        if current:
            out.append(" ".join(current))
            current = []
        if _fits(line, budget):
            current = [line]
        else:
            out.extend(_word_chunks(line, budget))
    if current:
        out.append(" ".join(current))
    return out


def observation_units(
    observation: str, item_budget: int, chunk_budget: int
) -> list[str]:
    """Passage bodies for one observation (departure 1).

    Structured records stay whole: the envelope object (e.g. the account) and
    each item of a top-level record list (each price, trade, position, scan
    result) is one passage, split at member boundaries only when it exceeds
    ``item_budget`` (the cap) or ~100 words. Unstructured content (candle
    series, plain text, JSON cut by the harness) is chunked into windows of
    ``chunk_budget`` tokens (a 1/k share of the cap) or ~100 words, so k such
    passages pack together.
    """
    item_budget = max(item_budget, _MIN_BODY_TOKENS)
    chunk_budget = max(min(chunk_budget, item_budget), _MIN_BODY_TOKENS)
    text = observation or ""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        # Not JSON, or JSON cut by the harness's 4,000-character limit: chunk
        # by lines (pretty-printed JSON) or ~100-word chunks (plain text).
        chunks = _line_chunks(text, chunk_budget) if "\n" in text else []
        return chunks or _word_chunks(text, chunk_budget) or [text]
    units: list[str] = []
    if isinstance(data, dict):
        envelope = {k: v for k, v in data.items() if not _is_record_list(v)}
        if set(envelope) - _TRIVIAL_ENVELOPE:
            units.extend(_split_obj(envelope, item_budget))
        for key, value in data.items():
            if not _is_record_list(value):
                continue
            if key == "candles":
                label = f"{key}:"
                units.extend(
                    f"{label} {s}"
                    for s in _split_list(value, chunk_budget - count_tokens(label))
                )
                continue
            for i, item in enumerate(value):
                label = f"{key}[{i}]"
                units.extend(
                    f"{label} {s}"
                    for s in _split_obj(item, item_budget - count_tokens(label))
                )
    elif _is_record_list(data):
        for i, item in enumerate(data):
            units.extend(f"[{i}] {s}" for s in _split_obj(item, item_budget - 2))
    else:
        units = _word_chunks(text, chunk_budget)
    return units or [text]


def split_passages(
    step: int,
    action: str,
    args: dict[str, Any],
    observation: str,
    cap: int,
    k: int = 1,
) -> list[str]:
    """Passages of one record, each "header + body", never larger than ``cap``.

    Structured items stay whole up to the cap; unstructured windows take a
    ``cap // k`` share so that k of them pack together (departure 1).
    """
    header = record_header(step, action, args)
    overhead = count_tokens(f"{_ID_RESERVE}{header} ")
    units = observation_units(
        observation, cap - overhead, cap // max(1, int(k)) - overhead
    )
    return [f"{header} {body}" for body in units]


def step_query(goal: str, observation: str, thought: str) -> str:
    """Departure 2: goal + last stated thought (intent) + latest observation."""
    parts = [goal or ""]
    if thought:
        parts.append(f"Intent: {thought}")
    if observation:
        parts.append(observation)
    return "\n".join(parts).strip()


def classifier_query(
    step: int, max_steps: int, goal: str, observation: str, thought: str
) -> str:
    """The classifier's input: "Step t/T" (as the step prompt shows it) + the step query.

    Retrieval uses ``step_query`` alone; only the classifier gets the position.
    """
    return f"Step {step}/{max_steps}\n{step_query(goal, observation, thought)}"


# -- packing ----------------------------------------------------------------------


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
    """Pack passages in the given order into one block of at most ``cap`` tokens.

    Passages are sized to fit (departure 1); one that still exceeds the cap
    alone is truncated rather than dropped. A later passage that no longer fits
    in the remaining space is skipped and the next one tried.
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


def newest_first(iteration_hits: list[list[str]]) -> list[str]:
    """Departure 4: the newest iteration's passages first, then earlier ones."""
    out: list[str] = []
    for hits in reversed(iteration_hits):
        for doc_id in hits:
            if doc_id not in out:
                out.append(doc_id)
    return out


# -- IRCoT helpers ----------------------------------------------------------------


def first_sentence(text: str) -> str:
    """IRCoT keeps only the first generated sentence of each reason step (§3.1)."""
    text = " ".join((text or "").strip().split())
    if not text:
        return ""
    return _SENTENCE_END_RE.split(text, maxsplit=1)[0].strip()


def sentence_terminates(sentence: str) -> bool:
    """IRCoT's stop test (§3.1): the CoT sentence contains "answer is:"."""
    return TERMINATION_MARKER in (sentence or "").lower()


REASONING_SYSTEM_PROMPT = (
    "You are the reasoning step of interleaved retrieval chain-of-thought "
    "(IRCoT) for an agent. Given the agent's current query, the memory "
    "passages retrieved so far, and the reasoning so far, write exactly ONE "
    "next sentence of reasoning: what the passages establish and what "
    "information is still missing. Name the missing information concretely, "
    "because your sentence is used as the next retrieval query. If the "
    "passages already contain the information the agent needs, write one "
    "sentence that contains 'So the answer is:' followed by that information. "
    "Output only the sentence."
)


# -- policies ---------------------------------------------------------------------


@dataclass
class MemoryRecord:
    """One past (action, args, observation) record and its passages."""

    record_id: str
    step: int
    action: str
    args: dict[str, Any]
    observation: str
    passage_ids: list[str] = field(default_factory=list)


@dataclass
class StepTrace:
    step: int
    route: str
    iterations: int = 0
    reasoning_calls: int = 0
    doc_ids: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    iteration_hits: list[list[str]] = field(default_factory=list)
    memory_tokens: int = 0
    empty_corpus: bool = False


def record_key(action: str, args: dict[str, Any], observation: str) -> str:
    """Identity of a record for exact-repeat deduplication (step excluded)."""
    return json.dumps(
        [action, args, observation], sort_keys=True, ensure_ascii=False, default=str
    )


class RetrievalMemoryPolicy(BaselinePolicy):
    """Shared retrieval memory for ``adaptive_rag`` and ``budgeted_retrieval``.

    Owns the passages (departure 1; exact repeat records stored once), the
    in-repo BM25 retriever (Adaptive-RAG §4.4), cap-bounded packing, the step
    query (departure 2) and the generator context (Adaptive-RAG §3.1; RAG §2.1:
    the generator is conditioned on the input and the retrieved passages
    only). Subclasses decide which strategy each step runs in ``step_context``.
    """

    policy_name = "retrieval"
    doc_prefix = "mem"

    def __init__(self, k1: float = 1.2, b: float = 0.75, **_ignored: Any) -> None:
        self.index = BM25Index(k1=k1, b=b)
        self.records: dict[str, MemoryRecord] = {}
        self.passages: dict[str, str] = {}
        self._passage_record: dict[str, str] = {}
        self._key_to_record: dict[str, str] = {}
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
            "see the goal, the latest tool result, and passages retrieved from "
            "your earlier tool results under 'Retrieved memory' (when any are "
            "retrieved)."
        )

    # -- memory -----------------------------------------------------------------

    def on_observation(
        self,
        agent: RealMemoryAgent,
        step: int,
        action: str,
        args: dict[str, Any],
        observation: str,
        thought: str,
    ) -> None:
        """Split a new record into passages and index them; exact repeats once."""
        key = record_key(action, dict(args or {}), observation or "")
        self._latest_observation = observation or ""
        if key in self._key_to_record:
            self.duplicates_skipped += 1
            return
        record_id = f"{self.doc_prefix}-{len(self.records) + 1}"
        record = MemoryRecord(record_id, step, action, dict(args or {}), observation)
        k, cap = self._limits(agent)
        for j, text in enumerate(
            split_passages(step, action, args or {}, observation or "", cap, k), 1
        ):
            pid = f"{record_id}.{j}"
            record.passage_ids.append(pid)
            self.passages[pid] = text
            self._passage_record[pid] = record_id
            self.index.add(pid, text)
        self.records[record_id] = record
        self._key_to_record[key] = record_id

    # -- query and single-step retrieval --------------------------------------------

    def query_for(self, agent: RealMemoryAgent, logs: list[AgentStepLog]) -> str:
        """Departure 2: goal + last stated thought + latest observation."""
        if logs:
            last = logs[-1]
            return step_query(agent.goal, last.observation or "", last.thought or "")
        return step_query(agent.goal, self._latest_observation, "")

    def _excluded(self) -> set[str]:
        """Passages of the record already in the generator's context (departure 2)."""
        return set(self._in_context)

    def _begin_step(self, step: int, logs: list[AgentStepLog]) -> None:
        self._current_step = step
        self._in_context = set()
        if logs:
            last = logs[-1]
            key = record_key(last.action, dict(last.args or {}), last.observation or "")
            record_id = self._key_to_record.get(key)
            if record_id:
                self._in_context.update(self.records[record_id].passage_ids)

    def _has_corpus(self) -> bool:
        return bool(set(self.passages) - self._excluded())

    def _single_step(self, query: str, k: int, cap: int) -> tuple[str, list[str]]:
        """§3.1 single-step: d = Retriever(q; D); top-k BM25 passages within the cap."""
        ranked = self.index.top(query, k, exclude=self._excluded())
        return pack_documents(ranked, self.passages, cap)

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
        """§3.1 generator input: the query and the retrieved passages only.

        Returns [system, goal, latest observation turn (if the turn before the
        current step turn is a user turn: a tool result, an internal action
        result or a harness message), current step turn (holding the retrieved
        passages), plus any parse-retry exchange inside the current step].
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
                "iteration_hits": [list(h) for h in t.iteration_hits],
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
            "memory_records": len(self.records),
            "memory_passages": len(self.passages),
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
        k1: float = 1.2,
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
            "retriever judges it necessary, passages retrieved from your earlier "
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
                    f"Query:\n{query}\n\nRetrieved passages:\n"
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

        Iteration i retrieves top-k passages for the current query (the step
        query, then the newest sentence). The collected set is ordered newest
        first (departure 4) and packed within the cap; the reasoner sees that
        block. Stop when the sentence contains "answer is:" or after
        ``max_iterations`` retrievals.
        """
        excluded = self._excluded()
        current = query
        for iteration in range(1, self.max_iterations + 1):
            trace.iteration_hits.append(self.index.top(current, k, exclude=excluded))
            trace.iterations = iteration
            if iteration == self.max_iterations:
                break
            block, _ = pack_documents(
                newest_first(trace.iteration_hits), self.passages, cap
            )
            sentence = self._reason(agent, query, block, trace.sentences)
            trace.reasoning_calls += 1
            trace.sentences.append(sentence)
            if not sentence or sentence_terminates(sentence):
                break
            current = sentence
        return pack_documents(newest_first(trace.iteration_hits), self.passages, cap)

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """§3: classify the step's query (§3.2), then run strategy A, B or C (§3.1)."""
        self._begin_step(step, logs)
        query = self.query_for(agent, logs)
        last = logs[-1] if logs else None
        route = str(
            self.classifier.predict(
                classifier_query(
                    step,
                    int(agent.max_steps),
                    agent.goal,
                    last.observation if last else self._latest_observation,
                    last.thought if last else "",
                )
            )
        )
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
      returns the top-k passages z ~ p_eta(z|x) and the generator is
      conditioned on x and those passages. There is no retrieve-or-not
      decision and no iteration. -> ``step_context`` runs one top-k retrieval
      on every step (Adaptive-RAG's single-step strategy B, applied
      unconditionally: no classifier, no route A, no IRCoT).
    - RAG §4: the corpus is split into short passages (disjoint 100-word
      chunks) -> ``split_passages`` (shared departure 1).
    - RAG §2.1 generator input -> the same ``build_messages`` as Adaptive-RAG:
      system, goal, latest observation turn, current step turn; no transcript.

    Departures (forced by the setting):

    1. **Retriever: BM25, not dense DPR (RAG §2.2).** DPR needs a trained
       bi-encoder (downloaded weights) and a vector index; this uses the sparse
       BM25 retriever Adaptive-RAG uses (§4.4), so ``budgeted_retrieval`` and
       ``adaptive_rag`` differ only in the routing decision.
    2. **Frozen generator, concatenated passages.** RAG fine-tunes the
       generator and query encoder jointly (§2.4) and marginalises over
       passages; here the acting LLM is frozen and reads the retrieved
       passages together in one prompt.
    3. **k and the token cap come from the budget regime** (RAG uses k = 5 or
       10 with no token budget).
    4. **Passages, query, dedup and empty corpus** are shared with
       ``AdaptiveRAGPolicy`` (module departures 1, 2 and 6): passages are
       agent-observation items, and the query is goal + last stated thought +
       latest observation because an agent step has no question.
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
        trace.iteration_hits.append(list(ids))
        trace.doc_ids = list(ids)
        trace.memory_tokens = count_tokens(text)
        return text, ids
