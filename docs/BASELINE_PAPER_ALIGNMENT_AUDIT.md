# Baseline Paper-Alignment Audit

This audit records whether each comparator used in the BA-HAM thesis benchmark is aligned with the mechanism it claims to represent. The goal is methodological honesty: these are controlled, mechanism-level baselines under a shared budget and agent interface, not vendor-author reproductions unless explicitly stated.

## Verdict Summary

| Architecture | Role in thesis | Paper / reference family | Alignment verdict |
|---|---|---|---|
| Budgeted Retrieval | Primary budget-aware retrieval baseline | Adaptive retrieval that pulls only as much evidence as a query needs (Self-RAG; Adaptive-RAG) | **Aligned as a mechanism-level budgeted retrieval proxy** |
| HiAgent | Primary structured-memory comparator | Hu et al., *HiAgent: Hierarchical Working Memory Management...* | **Aligned as a deterministic HiAgent-style working-memory implementation** |
| Agentic Plan Caching | Primary procedural-memory comparator | Agentic Plan Caching / test-time procedural memory | **Aligned as a deterministic APC-style plan-cache implementation** |
| `no_memory` | Negative control | Not a paper baseline | **Control only** |
| `full_context` | Upper-bound / expensive context control | Flat full-transcript context | **Control only** |
| `summary_only` | Compression control | Rolling-summary memory family | **Control only; not claimed as a named-paper reproduction** |
| `hybrid_rag` | Optional retrieval ablation | Hybrid lexical/semantic retrieval family | **Ablation only; not in primary thesis comparator set** |

Primary thesis comparisons should therefore name **Budgeted Retrieval, HiAgent, Agentic Plan Caching, and BA-HAM**. The other architectures are controls or ablations unless a separate paper-specific implementation is added.

---

## 1. Budgeted Retrieval

**Intended paper family:** adaptive / budget-aware RAG that decides how much evidence to retrieve per query (e.g., Self-RAG, Asai et al. 2024; Adaptive-RAG, Jeong et al. 2024). (An earlier draft anchored this to an unverifiable "AB-RAG 2026" preprint; the citation has been re-anchored to these established works.)

**Paper-level mechanism expected**

- Rank candidate memory/evidence items by query relevance.
- Retrieve a small initial evidence pack.
- Estimate whether the retrieved evidence is sufficient.
- Spend additional retrieval budget only when evidence appears insufficient.
- Obey top-k and context-token limits.
- Do not perform hierarchy maintenance, semantic indexing, procedural plan caching, or learned memory control.

**Implementation alignment**

- `src/baham/agent.py` routes `Architecture.FIXED_RAG` to `MemoryStore.retrieve_fixed(...)`.
- `src/baham/memory.py::retrieve_fixed` ranks by relevance, starts with one/two items, computes confidence from query-term coverage, mean relevance, and remaining budget fill, and expands only when confidence remains below threshold.
- `max_context_tokens` and `max_retrievals_per_step` are enforced.
- `tests/test_research_rigor.py` and `tests/test_coding_architectures.py` verify the token cap, early stopping, expansion when evidence is insufficient, and absence of hierarchy / plan-cache / archive machinery.

**Boundary / wording**

Call this **Budgeted Retrieval**, a controlled mechanism-level proxy for adaptive/budgeted RAG, not a reproduction of any one system. Its sufficiency signal is a deterministic lexical-coverage heuristic, not a learned confidence estimator. It answers: "Is BA-HAM better than a simple adaptive budgeted retriever under the same budgets?"

**Verdict:** aligned for thesis comparison.

---

## 2. HiAgent (`hiagent`)

**Reference:** Hu et al. (2025), *HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model*.

**Paper-level mechanism expected**

- Agent formulates subgoals rather than treating the whole task as a flat transcript.
- In-trial working memory is chunked around subgoals.
- Action-observation pairs belong to active subgoal chunks.
- Completed subgoals are replaced by concise summarized observations.
- Trajectory retrieval can expand summaries back into detailed action-observation pairs when needed.
- Cross-trial / long-term memory is not the main source of the advantage; the core comparison is hierarchical working-memory management.

**Implementation alignment**

- `src/baham/agent.py::_write_hiagent_memory` uses the plan/thought as the active subgoal, stores action-observation pairs with `subgoal_id`, and maintains a single active working chunk instead of a flat transcript.
- `src/baham/agent.py::_complete_hiagent_subgoal` writes summarized subgoal observations and marks detailed pairs as `obscured`, reflecting §3.3-style completed-subgoal compression.
- `src/baham/memory.py::retrieve_hiagent` first retrieves active/completed subgoal chunks and then performs trajectory expansion into detailed pairs for selected summarized subgoals, reflecting §3.4-style recall.
- The shared budget bounds both summary chunks and trajectory expansion, preventing HiAgent from receiving more retrieval slots than other comparators.
- Tests verify subgoal chunks, summary replacement, trajectory expansion, and budget-bounded expansion.

**Boundary / wording**

This is a deterministic HiAgent-style implementation under the BA-HAM benchmark harness. It is not the authors’ exact prompt stack or code. That is acceptable if the thesis says “HiAgent-style hierarchical working-memory comparator” or “mechanism-level implementation of HiAgent’s working-memory design.”

**Verdict:** aligned for thesis comparison.

---

## 3. Agentic Plan Caching (`agentic_plan_caching`)

**Reference family:** Agentic Plan Caching / test-time procedural memory for fast and cost-efficient LLM agents.

**Paper-level mechanism expected**

- During a workflow, accumulate an execution trace.
- On cache miss / after successful completion, extract a reusable structured plan template.
- Generalize the template by removing task-specific literals and context-specific evidence.
- Store procedural memory, not factual episodic memory.
- On similar future tasks, match cached plans using keywords / semantic similarity.
- Adapt the selected cached template to the current request.

**Implementation alignment**

- `src/baham/agent.py::_write_apc_memory` accumulates an `ApcTraceStep` log during the run and caches only when the workflow completes.
- `src/baham/comparators.py::build_apc_template_from_trace` extracts a structured template from the trace.
- `generalize_apc_text` strips observed evidence and numeric literals to avoid factual leakage into procedural memory.
- `src/baham/memory.py::retrieve_agentic_plan_cache` matches templates with keyword overlap plus deterministic hybrid relevance and returns an adapted plan item.
- APC does not write episodic recall or BA-HAM fact indexes.
- Tests verify cache timing, template generalization, keyword matching, adaptation, and procedural-only storage.

**Boundary / wording**

The paper may use lightweight learned models for extraction/adaptation. This prototype deliberately uses deterministic local extraction/adaptation to keep experiments reproducible and API-free. The thesis should call this an **APC-style procedural plan-cache comparator**, not an exact reproduction of a learned APC implementation.

**Verdict:** aligned for thesis comparison.

---

## 4. Controls and Optional Ablations

### `no_memory`

Negative control. It should retrieve nothing and prove that delayed recall is not silently available through hidden state. Tests verify this. Do not present it as a paper baseline.

### `full_context`

Expensive upper-bound control: keep as much context as the budget allows. Useful for showing the cost side of the quality-cost trade-off. Do not present it as SOTA.

### `summary_only`

Compression control: rolling summary under the same budget. It represents a common memory family, not a specific paper reproduction. If used in final tables, label it “summary-only control.”

### `hybrid_rag`

Optional ablation: relevance uses deterministic hashed semantic proxy plus lexical score. Not part of the primary paper-aligned baseline trio.

(The earlier `magma` graph-memory approximation has been removed from the codebase; it was never a reported comparator.)

---

## Live-comparison fairness fix

An earlier version of the live agent gave **BA-HAM alone** a policy-rule assist: the goal rule was pinned in semantic memory outside the fact-index cap, and the agent was refused an early finish until it restated that rule. HiAgent, APC, and Budgeted Retrieval received neither, so the assist confounded the live comparison (and plausibly contributed to BA-HAM's 18/18 on experiment `T1_T18`). The assist is now **off by default** (`RealMemoryAgent(..., policy_rule_assist=False)`), so the shared live loop carries the rule through each architecture's own memory mechanism. It remains an explicit opt-in only for reproducing the older artifacts. The deterministic store matrix is unaffected (the assist lives only in the live loop). This is disclosed in the manuscript's Baseline Validity subsection; the seeded fair re-run is future work.

---

## Examiner-Safe Claim

> The primary comparator set contains mechanism-level, paper-aligned implementations of Budgeted Retrieval, HiAgent-style hierarchical working memory, and Agentic Plan Caching-style procedural memory. All comparators run through the same `MemoryController` seam and share retrieval-count and context-token budgets. The implementations are deterministic controlled baselines, not claims of exact author-code reproduction.

## Validation Run

Latest targeted validation:

```bash
PYTHONPATH=src python3 -m unittest tests.test_coding_architectures tests.test_research_rigor.MemoryPolicyTest -v
```

Result: **27 tests passed**.
