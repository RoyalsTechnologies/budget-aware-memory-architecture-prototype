# Author-Code Reproduction Status

This note separates three standards that are easy to conflate:

1. **Exact author-code reproduction**: run the original authors' repository, prompts, dependencies, and benchmark environment.
2. **Author-code-informed adapter**: preserve the author's externally visible algorithmic semantics inside BA-HAM's shared benchmark harness.
3. **Mechanism-level proxy**: implement the paper mechanism deterministically when exact code cannot be used safely or fairly.

## Current Verdict

| Baseline | Public author/project code found | License status observed | Current implementation status |
|---|---:|---|---|
| Budgeted Retrieval / AB-RAG-style | No official AB-RAG repo found from available lookup | N/A | Mechanism-level budgeted retrieval comparator |
| HiAgent | `HiAgent2024/HiAgent` | GitHub API reported no license metadata | Author-code-informed HiAgent semantics; no vendored source |
| Agentic Plan Caching | `amangupta25/agentic-plan-cache` | README says MIT; GitHub API reported no license metadata | Author-code-informed APC semantics; no vendored source |

## Why not blindly vendor the repositories?

- **HiAgent**: the public repository was found, but no license metadata was reported. Without a license, copying source into this thesis repo would create avoidable redistribution risk.
- **APC**: the README states MIT, but the GitHub API did not report a license file. Until that is resolved, this project should not copy APC source directly.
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

Observed public-code mechanism:

- Cache is keyed by one normalized keyword / intent phrase.
- Cache uses LRU semantics.
- On cache miss, an expensive planner generates a plan.
- After execution, a two-stage template extractor strips query-specific reasoning/arguments and generalizes the plan.
- On cache hit, the template is adapted step-by-step using cheaper calls.

BA-HAM harness status:

- APC cache entries now store a normalized `cache_key` derived from the first extracted keyword.
- Writing a template for an existing key replaces the old entry, matching single-key cache semantics.
- The cache is capped at 128 entries and evicts the oldest APC templates, matching the public implementation's default LRU size.
- Retrieval first attempts exact single-key lookup before falling back to deterministic fuzzy matching for old artifacts and non-author-code benchmark compatibility.
- Retrieved templates are returned as adapted plan items, not factual episodic memories.

### Budgeted Retrieval

No exact public AB-RAG implementation was found with the available lookup path. The current comparator remains a controlled budgeted-RAG proxy:

- rank by relevance;
- retrieve a small initial evidence pack;
- estimate sufficiency from coverage/relevance/budget fill;
- expand only when confidence is low;
- enforce shared top-k and context-token limits;
- no hierarchy, plan cache, semantic fact index, archive, or learned controller.

## How to claim this in the thesis

Safe claim:

> We implement author-code-informed, mechanism-faithful comparators for HiAgent and Agentic Plan Caching inside a shared MemoryController benchmark harness, with explicit documentation of deviations from exact author-code execution. Budgeted Retrieval is a mechanism-level AB-RAG-style proxy because no directly usable official implementation was found.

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
