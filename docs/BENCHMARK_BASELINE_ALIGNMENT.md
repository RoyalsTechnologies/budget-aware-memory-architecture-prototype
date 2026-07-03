# Benchmark Baseline Alignment: HiAgent and Agentic Plan Caching

This note records how the prototype implements the two current benchmark papers so the thesis argument does not rely on vague or unfair baselines.

## Primary comparator: HiAgent

Reference: Hu et al. (2025), *HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model*.

Paper mechanism represented in the prototype:

- distinguishes in-trial working memory from cross-trial memory;
- avoids feeding the full action-observation history as a flat transcript;
- chunks working memory around subgoals;
- stores subgoal/action-observation memory chunks;
- retrieves active and completed subgoal chunks first;
- expands selected chunks to provenance-linked action-observation episodes.

Prototype files:

- `src/baham/models.py`: `Architecture.HIAGENT`
- `src/baham/agent.py`: HiAgent write path creates `hiagent_working_chunk`, `hiagent_active_subgoal`, and `hiagent_completed_subgoal` records.
- `src/baham/memory.py`: `retrieve_hiagent()` performs hierarchical chunk retrieval and provenance expansion.
- `tests/test_research_rigor.py`: `test_hiagent_uses_subgoal_working_memory_chunks` guards the implementation contract.

Important boundary: this is a deterministic paper-aligned implementation for controlled benchmarking, not a vendor-author reproduction of the authors' exact code or prompts.

## Secondary comparator: Agentic Plan Caching (APC)

Reference: Zhang et al. (2025/2026), *Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents*.

Paper mechanism represented in the prototype:

- extracts structured plan templates from completed/planning-stage execution traces at test time;
- stores plan templates as test-time procedural memory;
- attaches keyword metadata for matching future similar requests;
- matches new requests against cached plans using keyword overlap plus semantic similarity;
- adapts selected cached templates into compact task-specific plans before use;
- logs adapted plan-cache retrieval as plan-cache memory rather than factual episodic recall.

Prototype files:

- `src/baham/models.py`: `Architecture.AGENTIC_PLAN_CACHING`
- `src/baham/agent.py`: APC write path creates `apc_plan_template` records with `keywords`, `template_steps`, and `reuse_conditions` metadata.
- `src/baham/memory.py`: `retrieve_agentic_plan_cache()` performs keyword/semantic matching and deterministic lightweight adaptation into `apc_adapted_plan` records.
- `tests/test_research_rigor.py`: `test_agentic_plan_caching_uses_structured_templates_keywords_and_adaptation` guards the implementation contract.

Important boundary: the paper uses lightweight models for extraction/adaptation. The prototype uses deterministic local keyword extraction and template adaptation to keep experiments reproducible and API-free. This should be described as a faithful mechanism-level baseline, not an exact reproduction of the authors' deployed system.

## Recommended thesis wording

Use language such as:

> BA-HAM is benchmarked against mechanism-level implementations of HiAgent and Agentic Plan Caching. The HiAgent comparator implements hierarchical in-trial working memory using subgoal-centered action-observation chunks. The Agentic Plan Caching comparator implements test-time extraction, keyword matching, reuse, and deterministic adaptation of structured plan templates. These comparators are paper-aligned controlled implementations rather than direct reproductions of proprietary or unavailable code.

This wording supports a firm argument while staying methodologically honest.
