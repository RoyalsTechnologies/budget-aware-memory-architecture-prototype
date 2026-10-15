# Paper-faithful baselines: binding specification

This specification follows the fidelity audit (`docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md`).

- **Scope.** It defines the baselines used in any comparison run after 2026-10-15.
- **Legacy configurations.** `hiagent`, `agentic_plan_caching` and `fixed_rag` are retained unchanged and labelled *legacy*. They are the exact code that produced the results reported to date, so those results stay reproducible. They must not be described as faithful to their papers.
- **Rules.**
  - Every mechanism below cites the passage it implements.
  - Every departure from the paper is forced by the setting and is stated here, not hidden.
  - Each mechanism has a test that fails if it stops operating, written in the live observation format (the audit found that store-format tests hid live defects).

## Shared rules for the three faithful baselines

| Rule | Detail |
|---|---|
| Configuration names | `hiagent_paper`, `apc_paper`, `budgeted_retrieval` (RAG under the token budget) and `adaptive_rag` (adaptive retrieval). |
| Where they run | The live agent loop (LangGraph orchestrator) only. HiAgent and APC need an LLM for their defining mechanisms, so the deterministic store simulator does not run them; it keeps the legacy configurations. |
| Memory | Each baseline owns its memory through `baham.baselines.BaselinePolicy`. None of them uses BA-HAM's `MemoryStore` controller. |
| Context | Each baseline builds its own LLM context as its paper prescribes (see below). The harness adds nothing architecture-specific. |
| Shared harness | Goal, tool surface, tool-output formatting (raw, up to 4,000 characters, as for every non-BA-HAM architecture), step cap, horizon floor, harness-steering arm and scoring are shared. |
| Cost | Every auxiliary LLM call (summariser, keyword extractor, planner, adapter, retrieval reasoning, classifier) is charged to the architecture's `token_cost`. Each call is also recorded by role and model in `token_breakdown`, so per-model cost can be reported. |

## HiAgent (Hu et al., arXiv 2408.09559): `hiagent_paper`

| Mechanism | Paper | Implementation |
|---|---|---|
| Subgoal before action | §3.1: "prompt the LLM to first formulate a subgoal g_i"; App. B.2: format "Subgoal: … Action: …", one subgoal at a time | The model's JSON gains a `subgoal` field. A new, different subgoal string marks the previous subgoal complete. The prompt addendum follows App. B.2. |
| Working memory | §3.1: m_t = (g0,s0,…,g_{n-1},s_{n-1}, g_n, a_n0, o_n1, …); completed action–observation pairs are "obscured… substituting them with s_i" | Context = system prompt + task, then each completed (g_i, s_i), then the current subgoal's full action–observation pairs. No other transcript. |
| Summarisation | §3.3: s_i = S(g_i, o_0, a_0, …, o_t), produced by an LLM; the summary assesses whether the subgoal was achieved | When a subgoal completes, the LLM summarises its pairs and states whether g_i was achieved. The call is charged to HiAgent. |
| Trajectory retrieval | §3.4: the LLM "generates a retrieval function"; App. B: `retrieve(subgoal_id)` | `retrieve` is an action the model may emit with `{"subgoal_id": i}`. Per §3.1 m′ₜ, subgoal i's raw pairs then replace sᵢ at subgoal i's own position in working memory until the next subgoal begins. The action's observation only confirms the substitution. |
| Departures | — | One model for acting and summarising (the paper uses one too). Our goals are multi-phase portfolio workflows rather than the paper's five benchmark environments. |

## Agentic Plan Caching (Zhang et al., arXiv 2506.14852): `apc_paper`

| Mechanism | Paper | Implementation |
|---|---|---|
| Plan–act split | §2.1/§3: a planner LM produces the plan, which the actor executes | Per Alg. 2/3, the planner runs again after every actor response: on a miss the large planner (`apc_planner`), on a hit the small model adapting the cached template (`apc_adapter`, no large-planner calls). Each step's plan message goes into that step's turn. When the planner gives the final output, the actor is told to finish with it (the harness requires the actor to emit `finish`; this is the one departure in the loop). The actor is the standard agent with full transcript: APC changes how the plan is made, not the executor's context. |
| Cache key | §3, App. B.4.3: a cheap LM extracts "a keyword that captures the higher-level intent", independent of instance details | The small model extracts one intent keyword with the B.4.3 instruction. It is normalised (lower case, trimmed). |
| Hit/miss | §3: exact match between keywords; fuzzy matching rejected (Table 6) | Exact string match only. |
| Template creation | §3, App. B.4.4: rule-based removal of verbose reasoning, then an LLM filter removing entity names and numbers; created only on a miss and only after a correct execution | After a scored-successful episode that was a miss, the executed plan is filtered by rules, then by the LLM filter, and cached under the keyword. Hits and failed runs never write. |
| Adaptation on hit | §3, App. B.4.5: a small LM adapts the template to the new task | The small model (`llama3.2:1b`) adapts the template with the B.4.5 instruction. |
| Persistence | §1, Alg. 1: test-time memory reused across tasks | The cache persists across tasks within an arm and seed, in task order, via a JSON file. Hit rate and per-episode hit/miss are logged. |
| Eviction | §4: LRU | True LRU: a hit refreshes recency. Capacity follows the paper's explored range. |
| Cost | §4: cost from per-model pricing | `token_breakdown` separates large-model and small-model tokens. The headline token count includes both. |
| Departures | — | Large/small models are llama3.2-3b / llama3.2-1b, not GPT-4o / Llama-8B. The task stream is T1–T18, not the paper's datasets. |

## Budgeted Retrieval (Lewis et al., NeurIPS 2020): `budgeted_retrieval`

The thesis's central comparator, implemented as RAG under the regime's budget.

| Mechanism | Paper | Implementation |
|---|---|---|
| Retrieval | §2.1: for every input the retriever returns the top-k documents | Every step: BM25 top-k memory documents within the regime's token cap. No retrieve-or-not decision and no iteration. |
| Generator input | §2.1: the input plus the retrieved documents | Same context as `adaptive_rag`: system prompt, task, latest observation, current step with the retrieved documents. No transcript. |
| Departures | — | BM25, not dense DPR (§2.2); a frozen generator reading concatenated documents, not joint training with marginalisation (§2.4); k and the cap from the budget regime, not k = 5 or 10. Documents, deduplication and truncation are shared with `adaptive_rag`, so the two differ only in the routing decision. |

## Adaptive-RAG (Jeong et al., NAACL 2024, arXiv 2403.14403): `adaptive_rag`

The adaptive variant: the thesis describes Budgeted Retrieval as "in the spirit of adaptive retrieval that retrieves only as much evidence as a query needs", and this baseline tests that spirit directly. Self-RAG was not chosen because it requires a model fine-tuned with reflection tokens.

| Mechanism | Paper | Implementation |
|---|---|---|
| Three strategies | §3.1: no retrieval, a = LLM(q); single-step, a = LLM(q, d); multi-step, a_i = LLM(q, d_i, c_i) using IRCoT, stopping when solved or at a maximum step count | Per agent step, the query is the task plus the current situation. **A:** no memory in context. **B:** one BM25 retrieval of top-k memory documents under the regime's token cap. **C:** IRCoT-style loop in which the LLM writes one reasoning sentence and that sentence becomes the next query. It stops when the sentence says enough is known, or after 3 iterations (the paper gives no maximum). Reasoning calls are charged. |
| Retriever | §4.4: BM25 | BM25 (k1 = 1.5, b = 0.75) over memory documents, one per past (action, observation) record. |
| Generator input | §3.1: the query and the retrieved documents | Context = system prompt + task + retrieved documents + the latest observation. No transcript: memory is accessed through retrieval only, so the budget binds. |
| Classifier | §3.2: a smaller LM trained to predict A/B/C | A small trained classifier (multinomial logistic regression over hashed n-gram features of the query). The paper uses T5-Large (770M), which is impractical here; this is the stated departure. |
| Training labels | §3.2: label by the simplest strategy that answers correctly; if none does, fall back to the dataset's inductive bias | Labels come from running A, B and C and taking the simplest that reaches every needed fact. If none does, the label is B for single-fact steps and C for multi-fact steps. |
| Training data | §3.2/§4.4: training queries from the same datasets as the test queries, disjoint from them | Synthetic forex episodes in the live format: 8 task families, raw MT5 tool JSON with randomised values, harness messages, horizons of 5–47 steps (`baselines/adaptive_rag_training.py`). Goals, instruments, indicator settings, numbers and rules are disjoint from T1–T18, enforced by tests. The first classifier was trained on store-simulator queries; it routed every live query to A and was replaced. |
| Classifier result | — | Leave-one-family-out accuracy 0.699 against a 0.584 majority baseline. Route B is never predicted: under the balanced 130-token cap single-step retrieval rarely suffices, and every C label comes from the fallback. Diagnostic only, never used for training: on 90 live-format T1–T18 queries the routes are A 69 / C 21. |
| Departures | — | Classifier capacity (above); iteration cap 3; memory documents are agent observations, not Wikipedia passages. |

## What does not change

- BA-HAM.
- The scoring code.
- The store protocol.
- The legacy configurations.

Harness asymmetries that favour BA-HAM (rolling window, tool-output compaction, BA-HAM-only nudges) and the final-answer salvage are recorded in the audit. They are addressed separately, because they concern BA-HAM and scoring, not baseline fidelity.
