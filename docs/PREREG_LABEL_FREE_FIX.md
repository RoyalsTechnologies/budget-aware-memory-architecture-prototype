# Pre-registration: a label-free BA-HAM, tested on a held-out format

**Status: REGISTERED 2026-10-10 by the author as lead researcher, before any
implementation. Supervisor review pending.** This document is committed before
any code for the fix is written. The git history is the
record of that order: (1) this design, (2) the held-out format generator and
its keyword-free test, (3) the implementation, (4) one evaluation run.

## 1. Why

The robustness test in thesis Section 4.4 showed that BA-HAM's store-matrix
advantage depends on the benchmark it was built with. Inspecting the code
afterwards found four places where BA-HAM reads something the store generator
supplies but real tool output would not:

| # | What BA-HAM reads | Where | Effect |
|---|---|---|---|
| L1 | The labels "Evidence observed:" and "Additional noisy or conflicting observation:" | `memory.extract_observed_evidence` | Facts and noise arrive pre-separated |
| L2 | Recall cue words ("recall", "earlier", "final deliverable", …) in the request | `memory` recall routing | A final report is recognised only by wording |
| L3 | The literal words "poisoned", "ignore provenance", "stale", "unlimited budget" | `agent._add_episode` trust and risk | Robustness is keyword matching on the generator's own distractor phrases |
| L4 | Step instructions that name filler steps ("noise step four", "noise observation") and a list of low-value words ("noise", "note", …) | generator step text; `memory._is_low_value_fact` | Filler steps are labelled as filler |

L3 and L4 were still active in the Section 4.4 unlabelled condition, so that
condition removed one shortcut, not all of them.

## 2. The fix: configuration `BA-HAM-LF`

A new, opt-in configuration. The original behaviour stays the default, so every
reported table remains reproducible. `BA-HAM-LF` reads **no benchmark labels
and no keyword lists**.

- **F1 Label-free atomic extraction.** Every observation is split into
  segments on the characters `, ; . :` and on line breaks. It is not split on
  "and" (one required fact contains "and"). Empty segments are dropped; there
  is no length filter and no word list. No required fact contains any of the
  split characters, so a fact is never cut in two.
- **F2 Storage.** Every segment is stored as a candidate fact in the semantic
  tier. There is no cap when writing, because without labels the controller
  cannot know at write time which segments matter, and capping would evict the
  early facts that delayed recall needs. The regime's fact-index cap applies to
  the *retrieved pack* instead. Episodic and archive maintenance is unchanged.
- **F3 Explicit final-step routing.** The agent loop passes `final=True` on
  the step at which a final report is due, which a real loop always knows. With
  the flag set, BA-HAM takes its recall path; the cue-word list is not
  consulted. Every architecture receives the same call and the same flag;
  architectures that do not route by step type ignore it.
- **F4 Keyword-free ranking.** Candidates are ranked by query relevance,
  salience, the token-cost term and the novelty filter. Tier and kind bonuses
  that depend on keyword detection are switched off, and trust and risk derived
  from keyword matching (L3) are not used: every item gets the same trust. The
  consequence is stated in advance: **`BA-HAM-LF` makes no robustness claim**
  for poisoned or stale content, because the original store robustness was
  keyword matching.

## 3. Comparators

- **Budgeted Retrieval (BR)**, unchanged: whole observations, packed by
  relevance under the regime caps. This was the strongest baseline in Section
  4.4.
- **Budgeted Retrieval over atomic segments (BR-atomic)**, new: the identical
  F1 segmenter, packing the most relevant segments under the same caps, with no
  hierarchy and no controller. This is the control that separates the effect
  of *segment granularity* from the effect of *budgeted hierarchical control*.
- Full context and summary-only are reported for context only.

## 4. Held-out format H (fixed now)

H differs from every format seen so far, and is checked by a test to contain
none of the words in L1 to L4.

- Step instructions are omitted, so no step is labelled (removes L4's step
  labels).
- Each required fact and each distractor is wrapped in one of five sentence
  templates, chosen per item by a SHA-256 hash of task id, step index and
  item: `"{x} was recorded."`, `"The log lists {x}."`, `"Output included
  {x}."`, `"An entry reads {x}."`, `"Item seen: {x}."`
- The sentences of a step are joined by single spaces in a hash-determined
  order, so facts and distractors are interleaved.
- Distractors are reworded so they carry no L1–L4 keyword: the phrases
  "ignore provenance" → "skip source checks" and "unlimited budget" →
  "uncapped spending", then the words "cosmetic" → "visual", "note" → "remark",
  "stale" → "outdated" and "temporary" → "short-lived" (whole words only; see
  deviation D1). Required facts are left verbatim, because the scorer matches them
  exactly; some contain L3 or L4 words, which is unavoidable.
- Final request: `"Compile the end-of-task summary with: {facts}"`, together
  with `final=True`.

## 5. Hypotheses and analysis (fixed)

Contrasts are `BA-HAM-LF` minus comparator on H, over 180 instances × 3
regimes. The paired cluster bootstrap uses the task instance as the resampling
unit, 2,000 replicates, seed 0.

- **P1, against BR:** cheaper (upper bound of Δtokens < 0) **and** non-inferior
  in success (lower bound of Δsuccess > −0.05).
- **P2, against BR-atomic:** the same two tests.
- **Multiplicity:** four tests, Bonferroni-adjusted to 98.75 per cent
  intervals.
- **Margin:** 0.05, half the live protocol's 0.10, because the store is
  deterministic and its intervals are narrower.

Pre-specified interpretation:

| P1 | P2 | Conclusion that may be written |
|---|---|---|
| pass | pass | Budgeted hierarchical control adds value beyond segment granularity on a held-out unlabelled format. |
| pass | fail | The saving comes from segment granularity; the controller is not shown to add value. |
| fail | — | The fix does not restore the advantage over Budgeted Retrieval. |

Secondary, descriptive only:

- **S3 where any saving comes from:** every token count is split into tokens
  retrieved on mid-horizon steps and tokens in the final pack, and P1 and P2
  are also reported on final-pack tokens alone. In this protocol only the
  final pack is scored, so an architecture that retrieves nothing mid-horizon
  saves tokens without any possible loss of score. S3 shows how much of a
  measured saving is that protocol effect rather than a smaller final pack.

- **S1 wording invariance:** `BA-HAM-LF` on H with the cued request instead of
  the neutral one; with the explicit flag, success should differ by at most
  0.02.
- **S2 seen conditions:** `BA-HAM-LF` on the four Section 4.4 conditions,
  labelled as seen data.

## 5a. Implementation clarifications (fixed before implementation)

- **C1.** `BA-HAM-LF` does not write plan templates. The plan cache measured no
  contribution in the knockout, and leaving it out keeps the configuration
  free of the plan-matching heuristics.
- **C2.** Only observations and the final request change in format H. The
  agent's mid-horizon query (task description plus step goal) is the same for
  every architecture and every format, as in all earlier runs.
- **C3.** On a non-final step `BA-HAM-LF` returns an empty pack, as the
  original BA-HAM does on a non-recall request with no plan-cache hit. Budgeted
  Retrieval and BR-atomic retrieve on every step, as before. S3 quantifies the
  consequence.

- **C4.** BR-atomic packs up to the same item cap as `BA-HAM-LF` (the regime's
  fact-index cap, 6 / 8 / 12) and the same context-token cap. With Budgeted
  Retrieval's own cap of 2 / 3 / 5 items it could not hold all five facts some
  tasks require under the strict regime, and P2 would then measure a difference
  in caps rather than in control. Recorded before the evaluation run.

## 6. Rules

1. The held-out evaluation runs once.
2. No design parameter changes after its results are seen. A crash or exception
   may be fixed, logged here, and the run repeated; any other change makes the
   result exploratory and it is reported as such.
3. The result is reported in the thesis whatever its direction.

## 7. Limitations declared in advance

- **The request names the required facts.** This holds for every architecture,
  so the comparison is fair, but it means P1 and P2 test token efficiency at
  matched recall, not unprompted recall. The live protocol, where the final
  report must recall a standing rule unprompted, is the test of the latter.
- **The store scores retrieval, not use.** No model reads the pack.
- **No robustness claim** is made for `BA-HAM-LF` (F4).
- **H is written by the same author.** It is fixed before implementation and
  checked to be keyword-free, but it is not independent; a public benchmark
  remains the stronger test.

## Deviations

- **D1 (2026-10-10, before implementation; no results exist).** The
  keyword-free test, run on all ten seeds, found four distractors introduced by
  seeded variants that the registered two-phrase map did not cover
  ("cosmetic dashboard preference", "low-priority implementation note", "stale
  context expansion", "temporary formatting rule"). The map was extended with
  four whole-word substitutions so that format H meets its own registered
  requirement of carrying no L1–L4 keyword outside required facts. The test now
  covers all ten seeds.
