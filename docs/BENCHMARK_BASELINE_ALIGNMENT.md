# Benchmark Baseline Alignment: HiAgent and Agentic Plan Caching

This note records how the prototype implements the two current benchmark papers so the thesis argument does not rely on vague or unfair baselines.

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

Important boundary: this is a deterministic paper-aligned implementation for controlled benchmarking, not a vendor-author reproduction of the authors' exact code or prompts.

## Secondary comparator: Agentic Plan Caching (APC)

Reference: Zhang et al. (2025/2026), *Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents*.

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

This wording supports a firm argument while staying methodologically honest.
