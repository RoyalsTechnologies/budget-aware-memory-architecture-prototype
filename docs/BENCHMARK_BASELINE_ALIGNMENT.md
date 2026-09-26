# Benchmark Baseline Alignment: Budgeted Retrieval, HiAgent, and Agentic Plan Caching

This note records how the prototype implements the current comparator set so the thesis argument does not rely on vague or unfair baselines.

## Budget-aware comparator: Budgeted Retrieval

Reference family: adaptive and budgeted retrieval-augmented generation work, especially AB-RAG-style retrieval under a fixed evidence budget. This baseline is intentionally simple so it can isolate whether BA-HAM's gains come merely from enforcing a retrieval/context budget.

Mechanism represented in the prototype:

- ranks memory items by lexical relevance to the current query;
- starts with a small relevance-ranked pack;
- estimates confidence from query-term coverage, relevance, and budget fill;
- retrieves more only when the initial evidence appears insufficient;
- never exceeds the top-k retrieval count allowed by the active budget regime;
- stops before exceeding the active context-token budget;
- does not use BA-HAM hierarchy maintenance, semantic fact indexing, plan caching, archive compaction, or learned/utility control.

Prototype files:

- `src/baham/models.py`: `Architecture.FIXED_RAG`
- `src/baham/agent.py`: `Architecture.FIXED_RAG` retrieval path
- `src/baham/memory.py`: `retrieve_fixed(..., max_tokens=...)`
- `src/baham/web/app.py`: reports this baseline externally as **Budgeted Retrieval** while retaining `fixed_rag` only as a legacy/internal key
- `tests/test_research_rigor.py`: token-cap and API reproducibility guards

Important boundary: this is a reproducible mechanism-level budget-aware baseline, not a full reproduction of AB-RAG's confidence-estimation loop. It answers the committee question: "Does BA-HAM beat a simple adaptive budgeted retriever?"

## Primary comparator: HiAgent

Reference: Hu et al. (2025), *HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model*.

Paper mechanism represented in the prototype:

- distinguishes in-trial working memory from cross-trial memory;
- avoids feeding the full action-observation history as a flat transcript;
- prompts the agent to formulate subgoals before actions;
- chunks working memory around subgoals as action-observation pairs;
- replaces completed subgoals with summarized observations (§3.3);
- retrieves active and completed subgoal chunks first;
- uses trajectory retrieval to expand summarized subgoals back into detailed action-observation pairs when needed (§3.4).

Prototype files:

- `src/baham/models.py`: `Architecture.HIAGENT`
- `src/baham/comparators.py`: subgoal summarization and HiAgent memory kinds
- `src/baham/agent.py`: HiAgent write path with subgoal transitions, pair storage, and completion summarization
- `src/baham/memory.py`: `retrieve_hiagent()` performs hierarchical chunk retrieval and trajectory expansion
- `tests/test_research_rigor.py`: HiAgent contract and trajectory-retrieval guards
- `tests/test_coding_architectures.py`: HiAgent mechanism guards on real application-building runs

Important boundary: this is a deterministic paper-aligned implementation for controlled benchmarking, not a vendor-author reproduction of the authors' exact code or prompts.

Budget accounting: the shared per-step retrieval budget bounds the whole retrieved pack, including trajectory expansion. One retrieval slot is reserved for §3.4 expansion whenever a summarized subgoal is selected, so detailed action-observation recall stays reachable without granting HiAgent more context per step than the other comparators receive.

## Secondary comparator: Agentic Plan Caching (APC)

Reference family: Agentic Plan Caching / test-time procedural memory for fast and cost-efficient LLM agents.

Paper mechanism represented in the prototype:

- accumulates the execution log during a workflow;
- extracts structured plan templates only after a completed execution (cache update on cache miss);
- applies a rule-based filter to remove context-specific evidence and literals from cached steps;
- attaches keyword metadata for matching future similar requests;
- matches new requests against cached plans using keyword overlap plus semantic similarity;
- adapts selected cached templates into compact task-specific plans before use;
- stores procedural plan-cache memory only, not factual episodic recall.

Prototype files:

- `src/baham/models.py`: `Architecture.AGENTIC_PLAN_CACHING`
- `src/baham/comparators.py`: APC trace capture, rule-based generalization, and template extraction
- `src/baham/agent.py`: APC write path that caches one template after the final step
- `src/baham/memory.py`: `retrieve_agentic_plan_cache()` performs keyword/semantic matching and deterministic lightweight adaptation into `apc_adapted_plan` records
- `tests/test_research_rigor.py`: APC contract, cache-timing, and adaptation guards

Important boundary: the paper uses lightweight models for extraction/adaptation. The prototype uses deterministic local keyword extraction and template adaptation to keep experiments reproducible and API-free. This should be described as a faithful mechanism-level baseline, not an exact reproduction of the authors' deployed system.

## Recommended thesis wording

Use language such as:

> BA-HAM is benchmarked against mechanism-level implementations of HiAgent and Agentic Plan Caching. The HiAgent comparator implements hierarchical in-trial working memory using subgoal-centered action-observation chunks. The Agentic Plan Caching comparator implements test-time extraction, keyword matching, reuse, and deterministic adaptation of structured plan templates. These comparators are paper-aligned controlled implementations rather than direct reproductions of proprietary or unavailable code.

When including the budget-aware comparator, use:

> Budgeted Retrieval is included as a lightweight budget-aware baseline: it selects relevant memory items in small adaptive rounds under the same retrieval and context-token budget, but has no hierarchical maintenance, archive, plan-cache, utility objective, or learned controller. This isolates whether BA-HAM's gains come from budgeted retrieval alone.

This wording supports a firm argument while staying methodologically honest.
