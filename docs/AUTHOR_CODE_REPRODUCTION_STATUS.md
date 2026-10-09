# Author-Code Reproduction Status

This note separates three standards that are easy to conflate:

1. **Exact author-code reproduction**: run the original authors' repository, prompts, dependencies, and benchmark environment.
2. **Author-code-informed adapter**: preserve the author's externally visible algorithmic semantics inside BA-HAM's shared benchmark harness.
3. **Mechanism-level proxy**: implement the paper mechanism deterministically when exact code cannot be used safely or fairly.

## Current Verdict

| Baseline | Public author/project code found | License status observed | Current implementation status |
|---|---:|---|---|
| Budgeted Retrieval (adaptive/budgeted RAG; Self-RAG, Adaptive-RAG) | No single canonical implementation | N/A | Mechanism-level budgeted retrieval comparator |
| HiAgent | `HiAgent2024/HiAgent` (official; verified, pinned `cebdd8e`) | No license declared | Author-code-informed HiAgent semantics; no vendored source |
| Agentic Plan Caching | **No official author code found.** `amangupta25/agentic-plan-cache` is a third-party reimplementation (created 2026-03-02, not by the paper's authors) | n/a for author code | **Paper-informed** APC semantics; third-party defaults consulted; no vendored source |

## Why not blindly vendor the repositories?

- **HiAgent**: the public repository was found, but no license metadata was reported. Without a license, copying source into this thesis repo would create avoidable redistribution risk.
- **APC**: there is no author repository to vendor. The third-party reimplementation is not author code and must not be presented as such (see `docs/AUTHOR_CODE_PROVENANCE.md`).
- **Benchmark fairness**: exact author code often brings a separate agent loop, prompt format, tool interface, API model choices, and task environment. Running that code inside BA-HAM's harness requires an adapter; otherwise the comparison changes multiple variables at once.

## Implemented author-code-informed patches

### HiAgent

Observed public-code mechanism:

- Memory is a sequence of `Subgoal`, `Action`, and `Observation` records.
- Completed subgoals hide detailed action-observation trajectories.
- The prompt exposes explicit trajectory retrieval via `Action: retrieve(subgoal_id_1, subgoal_id_2, ...)`.
- The agent is instructed not to output two subgoals consecutively and to execute at least one valid action after each subgoal.

BA-HAM harness status:

- `Architecture.HIAGENT` stores action-observation pairs grouped by subgoal.
- Completed subgoals are summarized and detailed pairs are marked obscured.
- `retrieve_hiagent(...)` now honors explicit `retrieve(...)` syntax and returns only the requested subgoal trajectories under the shared token/retrieval budget.
- Automatic expansion remains available when the benchmark query selects a summarized completed subgoal, because the BA-HAM harness uses a `MemoryController.retrieve(query)` seam rather than the original AgentBoard action parser.

### Agentic Plan Caching

Observed mechanism (paper, plus a **third-party** reimplementation; there is no author code):

- Cache is keyed by one normalized keyword / intent phrase.
- Cache uses LRU semantics.
- On cache miss, an expensive planner generates a plan.
- After execution, a two-stage template extractor strips query-specific reasoning/arguments and generalizes the plan.
- On cache hit, the template is adapted step-by-step using cheaper calls.

BA-HAM harness status:

- APC cache entries now store a normalized `cache_key` derived from the first extracted keyword.
- Writing a template for an existing key replaces the old entry, matching single-key cache semantics.
- The cache is capped at 128 entries and evicts the oldest APC templates. The cap of 128 is the third-party reimplementation's LRU default, not a value from the paper.
- Retrieval first attempts exact single-key lookup before falling back to deterministic fuzzy matching, for compatibility with older artifacts.
- Retrieved templates are returned as adapted plan items, not factual episodic memories.

### Budgeted Retrieval

The comparator is a controlled adaptive/budgeted-RAG proxy in the family of Self-RAG and Adaptive-RAG (an earlier draft anchored it to an unverifiable "AB-RAG 2026" preprint):

- rank by relevance;
- retrieve a small initial evidence pack;
- estimate sufficiency from coverage/relevance/budget fill;
- expand only when confidence is low;
- enforce shared top-k and context-token limits;
- no hierarchy, plan cache, semantic fact index, archive, or learned controller.

## How to claim this in the thesis

Safe claim:

> We implement an author-code-informed HiAgent comparator (verified against the official repository, pinned commit) and a paper-informed Agentic Plan Caching comparator (no official author code exists; a third-party reimplementation was consulted for engineering defaults), both inside a shared MemoryController harness with documented deviations. Every material HiAgent deviation favours HiAgent, so BA-HAM's measured advantage over it is conservative. Budgeted Retrieval is a mechanism-level adaptive-RAG proxy.

Unsafe claim until more work is done:

> We exactly reproduce all baseline author repositories.

## Requirements for true exact reproduction

To upgrade from author-code-informed adapters to exact author-code reproduction:

1. Confirm license/permission for each upstream repository.
2. Pin upstream commit SHAs.
3. Add external clone/setup scripts rather than vendoring unlicensed source.
4. Run each baseline in its native environment and record raw logs.
5. Add a normalization layer that maps native outputs into BA-HAM's summary schema without changing the agent loop.
6. Report those exact-author-code runs separately from shared-harness runs, because they do not control for prompt, model, tool interface, or environment in the same way.

See `docs/AUTHOR_CODE_PROVENANCE.md` for the verification record and the HiAgent fidelity table.
