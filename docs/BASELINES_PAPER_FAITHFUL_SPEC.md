# Paper-faithful baselines: binding specification

This specification follows the fidelity audit (`docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md`).

- **Scope.** It defines the baselines used in any comparison run after 2026-10-15.
- **Legacy configurations.** `hiagent`, `agentic_plan_caching` and `fixed_rag` are retained unchanged and labelled *legacy*. They are the exact code that produced the results reported to date, so those results stay reproducible. They must not be described as faithful to their papers.
- **Rules.**
  - Every mechanism below cites the passage it implements.
  - Every departure from the paper is forced by the setting and is stated here, not hidden.
  - Each mechanism has a test that fails if it stops operating, written in the live observation format (the audit found that store-format tests hid live defects).

## Comparison set

Decision (2026-10-15): comparisons keep the thesis's three baselines, in their paper-faithful versions: `budgeted_retrieval`, `hiagent_paper` and `apc_paper`, against BA-HAM (`PAPER_COMPARISON_ARCHITECTURES` in `src/baham/coding_evaluation.py`). `adaptive_rag` remains implemented and tested but is excluded from the comparison set.

Two limitations of this set are stated, not hidden:

- APC is a cross-task plan cache aimed at serving cost rather than a factual memory, and each task occurs once per stream, so it is expected to run mostly with a cold cache. It is reported as the comparator for BA-HAM's plan-cache tier.
- The set includes no plain sliding-window or full-context control in the live run, so the share of BA-HAM's live saving due to its context window, rather than its memory tiers, is not isolated.

## Shared rules for the faithful baselines

| Rule | Detail |
|---|---|
| Configuration names | `hiagent_paper`, `apc_paper`, `budgeted_retrieval` (RAG under the token budget) and `adaptive_rag` (adaptive retrieval). |
| Where they run | The live agent loop (LangGraph orchestrator) only. HiAgent and APC need an LLM for their defining mechanisms, so the deterministic store simulator does not run them; it keeps the legacy configurations. |
| Memory | Each baseline owns its memory through `baham.baselines.BaselinePolicy`. None of them uses BA-HAM's `MemoryStore` controller. |
| Context | Each baseline builds its own LLM context as its paper prescribes (see below). The harness adds nothing architecture-specific. |
| Strict comparison (required, enforced) | The paper baselines always run in strict comparison mode (`RealMemoryAgent` forces it; `BAHAM_STRICT_COMPARISON` applies it to every architecture). Without it the shared harness would supply what their memory dropped. Strict mode means: the model's own final answer is scored with nothing appended; a run that never finishes fails with an empty answer; workflow steering, progress hints, repeat rejection, compaction hints, the rule gate and BA-HAM-only nudges and hard stop are all off; a bound currency must appear as a whole token (not inside "EUR_USD"); the horizon-floor refusal is a neutral message stating the step from which the report is accepted; every architecture is shown the same tool output (raw, up to 4,000 characters; BA-HAM's prompt-side compaction is off); the goal message does not name the architecture. The run manifest records the effective settings. `tests/test_fairness.py` fails if the agent loop treats any architecture in the comparison set differently: same goal message, system prompt apart from an architecture's own protocol addendum, tool output, refusal text, settings, nudges (none), scoring and token accounting. |
| Shared harness | Goal, tool surface, tool-output formatting (raw, up to 4,000 characters, as for every non-BA-HAM architecture), step cap, horizon floor and scoring are shared. Protocol note for the next run: `max_steps` must exceed the horizon floor (e.g. floor + 5), otherwise the final step is the only one on which a finish is accepted. |
| Cost | Every auxiliary LLM call (summariser, keyword extractor, planner, adapter, retrieval reasoning, classifier) is charged to the architecture's `token_cost`. Each call is also recorded by role and model in `token_breakdown`, so per-model cost can be reported. |

## HiAgent (Hu et al., arXiv 2408.09559): `hiagent_paper`

| Mechanism | Paper | Implementation |
|---|---|---|
| Subgoal before action | §3.1: "prompt the LLM to first formulate a subgoal g_i"; App. B.2: "Subgoal: … Action: …"; "You cannot output two subgoals consecutively" | A `subgoal` field is written only on the turn that starts a subgoal. Its presence is the boundary; a turn without it continues the current subgoal. Strings are never compared and `thought` is never consulted. The prompt addendum uses B.2's wording and a placeholder format example. |
| Working memory | §3.1: m_t = (g0,s0,…,g_{n-1},s_{n-1}, g_n, a_n0, o_n1, …); completed pairs are "obscured… substituting them with s_i" | Context = system prompt + task, then each completed (g_i, s_i), then the current subgoal's full action–observation pairs, then the step prompt. No transcript, no past model turns. |
| Summarisation | §3.3: s_i = S(g_i, o_0, a_0, …, o_t); the summary assesses whether the subgoal was achieved | One LLM call per completed subgoal, using the §3.3 prompt verbatim (achievement judgement included), on the same model and temperature as the policy, charged to HiAgent. |
| Trajectory retrieval | §3.4: the LLM "generates a retrieval function"; §3.1: m′ₜ puts subgoal q's detailed pairs into the context "rather than the summarized observation" | `retrieve` with `{"subgoal_id": i}` (or `retrieve(i)`) is a model action. Subgoal i's raw pairs then replace sᵢ at position i until the next subgoal begins; the action's observation only confirms it. |
| Departures | — | (1) The JSON carrier for B.2's protocol; if the harness repairs malformed JSON, a lost `subgoal` field counts as a continuation. (2) No in-context task demonstration (harness-wide); the §3.3 `{example}` slot is empty because the paper does not publish it. (3) The paper gives no lifetime for a retrieved trajectory; here it lasts until the next subgoal. (4) Lazy summaries: each summary is produced just before the next LLM call that reads it, so the context is identical, but no summary is bought at episode end. (5) Harness feedback (refused finish, horizon tick, parse error) is recorded as that action's observation, like the paper's "The action is not valid". (6) Pairs acted before any subgoal is stated join the first stated subgoal; if no subgoal is ever stated, HiAgent degenerates to STANDARD. (7) The budget regime does not cap m_t (the paper has no budget). (8) The experiment's model and temperature replace gpt-4-turbo at temperature 0, one model and one temperature for both roles. |

## Agentic Plan Caching (Zhang et al., arXiv 2506.14852): `apc_paper`

| Mechanism | Paper | Implementation |
|---|---|---|
| Plan–act loop | Alg. 2/3: while o is None, the actor executes the plan, then the planner (miss) or LightLM (hit) produces the next plan or the final output o; §4.1: at most 10 iterations | One planner round per actor step. **Miss:** the large planner runs as one supervisor chat using the Minion prompts (B.4.1, from the MIT-licensed Minions repository, verbatim apart from the worker description): an initial plan, then a CoT and a synthesis call after each response. The final prompt forces o at round 10. **Hit:** the small model adapts the template with B.4.5, given all prior responses; there are no large-planner calls. After o, no further LLM calls; a horizon-floor refusal re-relays o. An actor finish before o is refused. The actor is the standard agent with the full transcript: APC changes how the plan is made, not the executor's context. |
| Cache key | §3, App. B.4.3: a cheap LM extracts "a keyword that captures the higher-level intent" | The small model with the B.4.3 prompt verbatim. Normalisation strips an echoed label (e.g. "task/keyword:"), quotes, a trailing full stop and anything after the first line; nothing else. |
| Hit/miss | §3: exact keyword match; fuzzy matching rejected (Table 6) | Exact match only. |
| Template creation | §3: rule-based filtering then an LLM filter (B.4.4); only on a miss and only "once the agent successfully completes execution with correct outputs"; Alg. 3: the log is the (plan, response) pairs plus o | Written only when all of these hold: the episode was a miss; it was scored successful; the planner issued o; the answer relays o. The log is the (plan, response) pairs up to o. The rule-based filter drops reasoning and thoughts; then B.4.4 runs. A template that echoes the trace, or contains any digit or entity token from the task, is rejected and nothing is cached. |
| Adaptation on hit | Alg. 2, App. B.4.5: a small LM adapts the template each round | As above, small model, all prior responses. |
| Persistence and eviction | Alg. 1: test-time memory across tasks; §4.4: LRU | A JSON file per arm, seed and regime, reset on a fresh run. True LRU (a hit refreshes recency), capacity 100 (Table 4). |
| Departures | — | (1) The actor is the shared agent model (llama3.2:3b), because every architecture's actor must be identical; the paper's actor is the small model. (2) Planners are llama3.2:3b and llama3.2:1b, not GPT-4o and Llama-3.1-8B; the keyword and filter model coincides with the small planner (as in the paper's GAIA setup). (3) The final output o is relayed through the actor's finish, which the shared harness requires. (4) The correctness gate also requires the scored answer to relay o. (5) Cost is total tokens plus a per-role, per-model breakdown, not price-weighted. (6) Prompt edits: B.4.3 is verbatim; B.4.4/B.4.5 change one domain example each; the Minion prompts change only the worker description. (7) Robustness rules: tolerant parsing; invalid or rejected filter output caches nothing; observations in the rule-based trace are cut to 300-character excerpts. (8) Each task appears once per seed's stream, so hits occur only when two tasks share an intent keyword; `scripts/apc_keyword_check.py` reports the expected hit structure before a run. (9) A resumed run retries errored cells after later tasks have written templates, which perturbs the stream order; retried cells must be flagged in analysis. (10) The template filter rejects any digit, so shared protocol tokens such as "H1" or "RSI(14)" also block a write; with a 1B filter few templates may be written, so write and rejection rates are reported per stream next to the hit rate. (11) Caching also requires the scored answer to equal the planner's output (normalised), so additions by the actor cannot make an output "correct". |

## Budgeted Retrieval (Lewis et al., NeurIPS 2020): `budgeted_retrieval`

The thesis's central comparator: retrieval-augmented generation in its frozen retrieve-then-read form (Lewis et al., 2020), with the BM25 retriever the paper itself evaluates (§4, Table 6), under the regime's budget. It is not trained RAG: there is no joint training of retriever and generator and no marginalisation over documents. Verified against the full text of `docs/RetrievalAG.pdf`.

| Mechanism | Paper | Implementation |
|---|---|---|
| Passages | §4: the corpus is split into disjoint ~100-word passages | Each memory record is split into passages prefixed `step N action {args} ->`: one per structured item (account, each price, trade, position or scan result), split at JSON member boundaries only when too large; candle series, plain text and truncated JSON become windows of `cap // k` tokens or about 100 words. No fact is cut silently. |
| Retrieval | §2.1: the top-k passages for every input | BM25 top-k passages within the regime's token cap on every step; no retrieve-or-not decision and no iteration. |
| Generator input | §2.1: the input plus the retrieved passages | System prompt, task, latest observation, current step with the retrieved passages. No transcript. |
| Departures | — | (1) BM25 (Lucene defaults k1 = 1.2, b = 0.75), not dense DPR, which would need downloaded weights. (2) A frozen generator reads the concatenated passages; no joint training or marginalisation (§2.4). (3) k and the cap come from the budget regime, not k = 5 or 10. (4) The query is goal + the agent's last stated intent + the latest observation (an agent step has no question); the in-context record's passages are excluded. |

## Adaptive-RAG (Jeong et al., NAACL 2024, arXiv 2403.14403): `adaptive_rag`

The adaptive variant. The thesis describes Budgeted Retrieval as "in the spirit of adaptive retrieval that retrieves only as much evidence as a query needs"; this baseline tests that spirit directly. Self-RAG was not chosen because it requires a model fine-tuned with reflection tokens.

| Mechanism | Paper | Implementation |
|---|---|---|
| Three strategies | §3.1: no retrieval; single-step; multi-step (IRCoT) | **A:** no memory. **B:** one BM25 top-k retrieval within the cap. **C:** each iteration retrieves top-k for the newest reasoning sentence (one charged LLM call writes it). Collected passages are packed newest-first within the cap, so new evidence reaches the reasoner and the generator. Stops on IRCoT's "answer is:" or after 3 retrievals. |
| Retriever and generator input | §4.4: BM25; §3.1: query + retrieved documents | Shared with `budgeted_retrieval` (same passages, BM25, context). |
| Classifier | §3.2: a smaller LM trained to predict A/B/C | Multinomial logistic regression over hashed n-grams of the query. T5 would require downloading weights, which needs the user's consent. |
| Training labels | §3.2: the simplest strategy that answers correctly; else the dataset's inductive bias | Run A, B and C with the live policy's passages, query and packing; take the simplest whose context contains every needed fact. Otherwise B for a single needed fact, C for several. |
| Training data | §3.2/§4.4: queries from the same datasets as the test queries, disjoint from them | Synthetic forex episodes reproducing the strict harness (no steering), 8 task families, raw MT5 tool JSON, horizons of 5–47 steps. Goals, instruments, settings, numbers and rules are disjoint from T1–T18, enforced by tests. |
| Classifier result | — | The classifier query is "Step t/T" + goal + last thought + latest observation (retrieval uses the query without the step line). Explicit step-position features are added, because a linear model cannot read the numbers as T5 would. Nested held-out accuracy 0.744 against a 0.70 majority baseline (recall A 0.844 / B 0.000 / C 0.534): a modest gain. Under the balanced 130-token cap almost every C label is the fallback, because a report needs about four facts that do not fit, so retrieval cannot assemble a full report under this budget. B is never predicted (1.3% of labels). Diagnostic only, never used for training, on 18 T1–T18 goals with real payloads: the report step routes to C on 17–18 of 18; early steps route to A on 89 of 90. |
| Departures | — | When the step limit exceeds the horizon floor and the model monitors once more before reporting, the query carries no signal that the next step is the report step (the query is built before the agent acts), so routing on that step is ambiguous and delayed recall depends on when the model finishes. Shares Budgeted Retrieval's departures 1, 3 and 4. Iteration cap 3 (the paper gives none; IRCoT uses 8). The generator receives the passages, not the reasoning sentences (§3.1 footnote 1). Labels are built under the balanced regime with a deterministic simulated reasoning sentence and the approximate token counter. |

## What does not change

- BA-HAM.
- The scoring code.
- The store protocol.
- The legacy configurations.

The final-answer salvage and all harness assists are excluded from paper-faithful comparisons by strict mode (above); legacy runs keep them, so reported results reproduce. `run_forex_evaluation` refuses to compare paper baselines with other architectures unless `BAHAM_STRICT_COMPARISON=true`, so every architecture in a comparison runs under the same conditions. Decision (2026-10-15): BA-HAM's context window is part of its specification. Its prompt holds the system prompt, the task, the latest tool result and the current step with its memory pack, which mirrors how each baseline defines its own context policy. It is stated in the thesis (§3.3.1, §3.5.1, §3.5.2) and the manuscript. `BAHAM_CONTEXT_WINDOW=false` is the full-transcript ablation that measures the window's share of the saving. BA-HAM's final-step recall cue (`_memory_query`) is part of its retrieval policy; the step position it uses is available to every architecture through the shared step prompt. Prompt-side compaction of tool output is not part of BA-HAM: strict mode shows every architecture the same tool output.
