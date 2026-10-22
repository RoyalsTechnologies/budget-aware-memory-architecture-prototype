# Pre-registration: T1–T18 v4, replication on a second model

Status: REGISTERED 2026-10-21, under the author's instruction to complete the planned replication, before any v4 episode was run. A one-task smoke test on development task d01 (seed 0) checked only that the agent loop runs on this model; its output is not part of the registered data. Each run's protocol card records the commit and the hashes of the task file, this document and the controller checkpoint. Deviations are logged in §8.

## 1. Question

Do the v2 conclusions hold on a second model from a different family? The v2 conclusions were:

- BA-HAM is cheaper than all three paper-faithful baselines (H1).
- BA-HAM is non-inferior in success to HiAgent and APC, but not established against Budgeted Retrieval (H2).
- BA-HAM's memory is essential within its window (v3 stage 1, W1 and W2).

v2 used Llama-3.3-70B. This run changes only the agent model.

## 2. Arms

BA-HAM (A0), Budgeted Retrieval, HiAgent and APC (all paper-faithful, as in v2), and BA-HAM window-only (A1, `BAHAM_MEMORY_PACK=false`, as in v3 stage 1). All arms run side by side under identical conditions.

## 3. Hypotheses (confirmatory)

For each baseline *b*, BA-HAM minus *b* over paired task–seed instances:

- **H1 (cost).** The adjusted interval for Δ tokens lies entirely below 0.
- **H2 (quality).** The lower bound of the adjusted interval for Δ success exceeds −0.10.
- **W1.** Δ delayed recall (A0 − A1) lies entirely above 0.
- **W2.** The lower bound of Δ success (A0 − A1) exceeds −0.10.

**Replication criterion.** A v2 verdict replicates when the same hypothesis gives the same verdict for the same baseline on this model.

## 4. Secondary analyses (reported, not confirmatory)

The relative token saving against each baseline, with the 30% "substantial" threshold; Δ delayed recall; mechanism logs as in v2.

## 5. Design

Identical to v2 (`docs/PREREGISTRATION_T1_T18_V2.md` §4) except for the agent model:

| Item | Setting |
|---|---|
| Agent model | `qwen/qwen3-235b-a22b-2507` (instruct, non-thinking) through OpenRouter, pinned to DeepInfra (FP8) with fallback disabled |
| APC small model | `meta-llama/llama-3.1-8b-instruct`, unchanged from v2, so that only the agent model changes |
| Everything else | As in v2: tasks `data/tasks/long_horizon_forex_v2.jsonl`; seeds 0–2; balanced regime; strict comparison mode; temperature 0.7; at most 2,048 output tokens per call; mock broker; the v2 controller checkpoint pinned by hash; client timeout of 300 seconds |

The model was chosen before any v4 episode, for three reasons: it comes from a different family than v2's Llama; it is served by the same provider as v2; and it is low in cost. A one-task smoke test on a development task checks only that the agent loop runs.

## 6. Analysis

- H1 and H2: `src/baham/prereg_analysis.py`, as in v2. There are three baselines × 2 hypotheses, so intervals are adjusted to 99.17%.
- W1 and W2: `src/baham/prereg_v3_fidelity.py` (`stage="window"`), with intervals at that registration's level of 99.375%.
- Secondary analyses: `src/baham/prereg_v2_secondary.py`.

Paired cluster bootstrap, 2,000 replicates, seed 0. Listwise exclusion of any instance with an error row in any arm; the run is inconclusive if more than 20% of instances are excluded.

## 7. Exclusions, failures and resumes

As in v2 §7.

## 8. Deviations

Run: launched 2026-10-21 15:27 UTC at commit a21c7eb; finished 2026-10-22 04:51 UTC. Ledger: `docs/results/T1_T18_V4_resume_ledger.txt`.

- **V1 (counted resume #1).** The author paused the run at 20:46 UTC to leave the machine, stopping all shards. Completed cells were kept, and the run resumed at 22:04 UTC.
- **V2 (provider rate limiting).** Ten cells failed with HTTP 429: "qwen/qwen3-235b-a22b-2507 is temporarily rate-limited upstream". A provider-outage resume, not counted, recovered two of them. Eight error rows remain, all at seed 2: APC on t09, t13, t14, t15 and t18, and HiAgent on t16, t17 and t18. Under §6 they exclude 7 of 54 instances listwise (13%), below the 20% threshold, so the run is valid with 47 instances. Each instance is excluded from every comparison, so the exclusion cannot favour any architecture. No further retry was made, because the limit persisted for hours.

## Estimated cost

About 40M tokens, roughly US$4–5 at the provider's prices.
