# Architecture fidelity audit (2026-10-15)

Four independent audits compared each architecture used in the reported
results with its source: HiAgent with Hu et al. (`docs/HIAGENT.pdf`, arXiv
2408.09559v1), APC with Zhang et al. (`docs/AgentPlanCaching.pdf`, arXiv
2506.14852v2), Budgeted Retrieval with the adaptive-retrieval literature it is
described as following (Self-RAG, Adaptive-RAG, RAG), and BA-HAM with its own
specification in the thesis (Chapter 3) and the manuscript. Key claims were
re-verified directly against the code and the confirmatory run logs before this
record was written. The audit was run after the confirmatory analysis; it does
not change the registered verdicts, but it changes what they can be attributed
to.

## Summary

| Architecture | Verdict | Most consequential finding |
|---|---|---|
| HiAgent | Not faithful in the live agent | Its three defining mechanisms (LLM subgoals, replacing completed-subgoal trajectories with summaries, model-requested `retrieve`) do not operate; the live prompt is the full transcript plus a near-empty memory block. |
| APC | Not APC in any reported experiment | The plan cache is created per episode and discarded, so it never hit: 0 of 4,383 live steps retrieved anything. No small-model adaptation, so its cost lever cannot appear. |
| Budgeted Retrieval | Not an adaptive retriever; not budgeted live | Retrieves every step (early stopping fires ~1–2% of store calls, 0 live); in the live agent it keeps the full raw transcript. |
| BA-HAM | Components match their formulas, but the reported system does not behave as specified | An undocumented BA-HAM-only rolling window and tool-output compaction produce the live token saving; the utility function and gates never run in the main configuration. |

## Verified findings

### Shared harness (affects every live comparison)

- **Transcript policy differs by architecture** (`src/baham/agents/base.py:1051-1077`).
  - Every comparator keeps the full chat transcript.
  - BA-HAM alone keeps a window of system prompt + goal + last 1–2 turns.
  - Per-step tokens over the 40-step horizon:

    | Architecture | first step | last step |
    |---|---|---|
    | BA-HAM | ~1,350 | ~1,490 (flat) |
    | Budgeted Retrieval | ~1,355 | ~12,050 |

  - About 1,350 of BA-HAM's per-step tokens are the fixed preamble. The memory pack is a few per cent of its cost.
- **Tool-output compaction applies to BA-HAM only** (`base.py:143-152`). Comparators receive up to 4,000 raw characters per tool result; BA-HAM receives at most 12 extracted facts.
- **Finish nudges, the digest, the progress line and the hard stop are BA-HAM-only** (`base.py:952-1042, 1146-1159`). They ignore the harness-steering flag, so they stay on in the steering-off arm.
- **Final-answer salvage applies to every architecture** (`base.py:232-302`). It appends observed balance, currency, trade count, RSI values and candle timeframes to every final answer. Live delayed recall is therefore saturated by the harness (1.000 for all) and does not measure memory.
- **Standing rules are stated in the goal message**, which every architecture always sees. The live rule checks measure whether the model restates its prompt, not whether memory retained the rule.

### HiAgent

- **Full transcript (critical).** The live prompt is STANDARD prompting plus a block capped at 75/130/210 tokens. The paper reports HiAgent at −35% context tokens against STANDARD; here it cannot be cheaper than STANDARD.
- **No LLM subgoals (critical).** The "subgoal" is the free-text `thought` field, and any change in it starts a new subgoal. Live, every step is its own one-pair subgoal.
- **Empty summaries live (critical).** Pairs are stored as "HiAgent action-observation pair: …", which the evidence extractor (`memory.py:255-282`) does not parse. Summaries therefore carry no observation content. This contradicts `AUTHOR_CODE_PROVENANCE.md`, which says summaries "keep exact values".
- **Packs are crowded out (major).** Per-step "active subgoal" boilerplate items outrank the summaries. Expansion replaces the current subgoal's pairs instead of adding to them.
- **Retrieval is never model-initiated (major).** The `retrieve(id)` parser reads the harness query, never model output.
- **Net direction.** Strongly disfavours HiAgent on tokens. Mixed on success: its memory carries no information, but the raw transcript holds everything.

### APC

- **Cache never persists (critical).** Each episode gets a fresh store, and the template is written at the end and discarded. There were 0 hits in any reported run. Live "APC" is a full-transcript agent with no memory.
- **Wrong cache key (major, latent).** The key is the alphabetically first token, so 5 of the first 6 tasks share the key `account_summary`. A fuzzy fallback, which the paper explicitly rejects, turns every lookup into a hit.
- **No LLM template filter and no small-model adaptation (critical for cost).** Templates are cached regardless of correctness. "Adaptation" is string concatenation. Cost is counted in uniform tokens, so APC's large-to-small model saving cannot appear.
- **Termination (major).** BA-HAM, not APC, received an "APC finish-once" stop rule.
- **Fit to the task (critical, validity).** APC is cross-task procedural memory whose filter deliberately strips facts. A cold-cache, single-episode delayed-recall task gives it nothing to do; in the store it equals no-memory.

### Budgeted Retrieval

- **No retrieve-or-not decision (critical, store).** It retrieves on every step. Mid-horizon packs make up 492 of its 569.9 store tokens and are never scored. With final-step-only retrieval (reproduced with the store runner):

  | Format | Budgeted Retrieval, final-step only | Budgeted Retrieval, final-step only + dedup | BA-HAM |
  |---|---|---|---|
  | Labelled store | 77.8 tokens at 0.9815 | — | hybrid 149.9 tokens at 0.9630 |
  | Held-out format | 65.5 tokens | 48.6 tokens at 0.9806 | BA-HAM-LF 33.0 tokens at 0.9880 |

  - On the labelled store, the headline "420 fewer tokens than BR" reverses sign.
  - On the held-out format, BA-HAM-LF remains cheaper.
- **Early stopping is effectively inert (major).** Confidence is measured against every term of the full goal, so it fired in ≈1–2% of store calls and 0 of 4,382 live retrievals. The thesis and manuscript wording "adaptive" / "confidence-based early stopping" is inaccurate.
- **Duplicates (major).** BR indexes a WORKING copy plus its EPISODIC twin and does not deduplicate.
  - Exact-text dedup lowers BR store tokens from 569.9 to 506.0.
  - It raises BR-atomic's success from 0.8917 to 0.9315, so the P2 selection effect falls from 9.6 to about 5.7 points.
- **Not budgeted live (critical).** BR keeps the full raw transcript plus a pack that duplicates it. About 18% of its live candidate items exceed the cap and are never retrievable.

### BA-HAM

- **Rolling window (critical, undocumented).** It contradicts thesis §3.3.1/§3.5.1 and the manuscript's statement that "changing the architecture changes memory behavior only".
  - It produces the live H1 saving. APC retrieved nothing yet cost 180k–226k tokens, so pack omission cannot explain the 3–5.5× gap.
  - It plausibly causes the H2 deficit: with steering off, BA-HAM ended with an explicit `finish` in 8 of 54 episodes, against 49–53 for the comparators, and repeated tool calls it could no longer see.
- **Utility function and gates never evaluated (major).** In the main configuration, `retrieve_baham` returns early (index-only on recall queries, empty otherwise; `memory.py:728-753`). The scoring loop was reached 0 / 1,158 times in an instrumented store run.
  - Store results therefore reflect "empty mid-horizon pack + labelled fact index at the end", not utility ranking.
  - The weight-sensitivity explanation (§4.7) describes the wrong mechanism.
- **Learned controller.**
  - The store-matrix "learned" row runs with `prefer_rl=False`, so it is the utility twin.
  - Live, the learned policy always chooses (mixed, k=1, update_fact_index). The maintenance head has no effect because the hard constraints already refresh the index.
- **Tiers.** In the live agent only the fact index is ever read. The working, plan-cache and semantic-abstraction tiers are written but never read.
- **Match.** Budget regimes, the utility and safety equations, the gates, the novelty filter, the hard constraints, the action space and the policy form are all transcribed faithfully.

## Consequences for the reported claims

| Claim | Status after audit |
|---|---|
| Store: 84.3% below full context, 420 below BR at equal success | The BR contrast is an artefact of BR retrieving every step; it reverses under final-step-only BR. |
| Robustness test (benchmark dependence) | Stands. |
| Label-free P1 (cheaper than BR) | Stands in direction; the margin shrinks from 222 tokens to the final-pack difference (33.0 vs 48.6–65.5). |
| Label-free P2 (controller adds value beyond granularity) | Stands but smaller: about 5.7 points after deduplicating BR-atomic. |
| Live H1 (3–5.5× cheaper) | True as measured. Attributable to the BA-HAM-only transcript window and compaction, not to memory selection; the comparators were not faithful to their papers. |
| Live H2 (non-inferiority fails) | Stands. The likely cause is the same window, a BA-HAM design choice that was not documented. |
| Live H3 (no sign flip) | Holds as measured, but BA-HAM-only aids stayed on in the steering-off arm. |
| Live delayed recall | Not a memory measure: saturated by the harness salvage. |
| RQ3 learnability | The live policy is degenerate (always mixed, k=1). |

## Documents that contradict the code

`docs/AUTHOR_CODE_PROVENANCE.md` and `docs/AUTHOR_CODE_REPRODUCTION_STATUS.md` say "every material deviation favours HiAgent", HiAgent summaries "keep exact values", and APC uses "LRU semantics". `docs/BASELINE_PAPER_ALIGNMENT_AUDIT.md` says APC matches on "keywords / semantic similarity" and gives the verdict "aligned". The thesis and the manuscript say "changing the architecture changes memory behavior only" and describe BR as adaptive with confidence-based early stopping. All of these are contradicted by the findings above.

## Fixes, ranked

1. **One prompt policy for every architecture in the live loop.** Use the same window or none, the same tool-output compaction or none, and no accumulation of past packs. Then run an attribution ablation: BA-HAM without the window, and the comparators with it.
2. **Faithful comparators.**
   - HiAgent: its own context builder (subgoal + summary pairs replacing completed trajectories, current-subgoal pairs), an explicit subgoal field, `retrieve(id)` as a model action, and a summariser charged to its tokens.
   - APC: a cache persisted across episodes within an arm, an intent key with exact match only, a filtered template cached only on success, small-model adaptation, and cost reported by model.
   - BR: a retrieve-or-not gate, WORKING removed and deduplication, and coverage measured on the request terms.
3. **Score model-authored text only.** Remove the final-answer salvage, or report salvage-free scores. Put the standing rule into a step-1 observation rather than the persistent goal, so the live probe tests memory.
4. **Specify BA-HAM as run, or change it to match its specification.** Either document the window, the compaction and the nudges as part of the architecture, or remove them. Make the main path rank by utility, or describe the index-only path honestly. Relabel the store "learned" row.
5. **Correct the documents listed above** and the thesis/manuscript method text.

Fixes 1–3 change the live comparison and require a new pre-registered run.

## Resolution for the baselines (2026-10-15)

Paper-faithful baselines are implemented to the binding specification in
`docs/BASELINES_PAPER_FAITHFUL_SPEC.md` and owned through
`src/baham/baselines/`:

| Configuration | Paper | Tests |
|---|---|---|
| `hiagent_paper` | Hu et al. (subgoals, LLM summaries that replace completed trajectories, §3.3 prompt verbatim, `retrieve(subgoal_id)` at position q per §3.1 m′ₜ) | `tests/test_hiagent_paper.py` |
| `apc_paper` | Zhang et al. (LLM intent keyword with B.4.3 prompt verbatim, exact match, per-round planner loop of Alg. 2/3, template cached only after a correct miss with rule plus B.4.4 LLM filter, small-model adaptation, persistent LRU cache) | `tests/test_apc_paper.py` |
| `budgeted_retrieval` | Lewis et al. (top-k BM25 retrieval under the token cap on every step; context = query + retrieved documents) | `tests/test_budgeted_retrieval_paper.py` |
| `adaptive_rag` | Jeong et al. (trained A/B/C classifier on in-domain synthetic episodes disjoint from T1–T18; BM25 single-step; IRCoT-style multi-step) | `tests/test_adaptive_rag_paper.py`, `tests/test_adaptive_rag_training.py` |

Testing:

- Every test drives the real agent loop with live-format tool output.
- Each implementer deliberately broke the defining mechanisms and confirmed that a test failed every time.
- Every auxiliary LLM call is charged to the architecture and recorded by role and model.
- The legacy configurations (`hiagent`, `agentic_plan_caching`, `fixed_rag`) are unchanged, so the reported results stay reproducible.

Still open, because they concern BA-HAM and scoring rather than baseline fidelity:

- the BA-HAM-only rolling window, tool-output compaction and nudges;
- the final-answer salvage;
- the standing rule's placement in the goal.

A new pre-registered live run is needed before any comparison with these baselines is reported.

## Final verification (2026-10-15)

Two rounds of independent adversarial audits re-checked the four paper-faithful baselines. The auditors did not write the code. Each round drove the real agent loop through adversarial scenarios, followed by a live run on llama3.2-3b. Final verdicts, all under strict comparison mode (enforced for these baselines):

| Configuration | Verdict |
|---|---|
| `hiagent_paper` | Faithful with stated departures |
| `apc_paper` | Faithful with stated departures |
| `budgeted_retrieval` | Faithful with stated departures |
| `adaptive_rag` | Faithful with stated departures |

All departures are listed in `docs/BASELINES_PAPER_FAITHFUL_SPEC.md`. `run_forex_evaluation` refuses to compare paper baselines with other architectures unless `BAHAM_STRICT_COMPARISON=true`.

The live strict-mode run showed that the 3B model rarely completes the tasks once the harness stops helping, so every architecture scored at or near zero. A meaningful live comparison therefore needs a stronger model.

Still open:

- Resolved: BA-HAM's context window is specified as part of BA-HAM, with a full-transcript ablation (`BAHAM_CONTEXT_WINDOW=false`). Prompt-side tool-output compaction is off in strict mode, and `tests/test_fairness.py` checks that the agent loop is identical for every architecture.
- `max_steps` greater than the horizon floor in the next run's task file.
