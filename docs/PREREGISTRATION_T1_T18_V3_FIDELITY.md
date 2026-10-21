# Pre-registration: T1–T18 v3, baseline fidelity and window-only control

Status: REGISTERED 2026-10-21 (branch `research/novelty`), approved by the author before any v3 episode was run. The commit that sets this status is the registration; each stage's protocol card records that commit and the hashes of the task file, this document and the controller checkpoint. Deviations after registration are logged in §9.

## 1. Questions

1. **Fidelity.** Holding the model, provider, agent loop, tasks, seeds and BA-HAM fixed, does replacing paper-faithful baselines with simplified reimplementations change the registered conclusions about BA-HAM?
2. **Window versus memory.** Does BA-HAM's memory (its memory pack and action ledger) contribute beyond its context window?

The v1 and v2 runs differed in four ways at once: baseline fidelity, model, agent loop and BA-HAM's own context handling. A comparison between them therefore cannot attribute the change in conclusions to fidelity. This run changes one factor at a time.

## 2. Arms and stages

The run is executed in two stages, both registered here before either starts. Every stage reruns BA-HAM (A0), so each contrast compares arms run concurrently under identical conditions.

- **Stage 1, `window`:** A0 and A1. Tests W1 and W2.
- **Stage 2, `fidelity`:** A0, F1–F3 and L1–L3. Tests D1 and D2.

The stages can run at different times; stage 2 may run after stage 1's results are known, because no stage-2 setting depends on them.

| Arm | Architecture | Role |
|---|---|---|
| A0 | `baham` | Reference (as registered in v2) |
| A1 | `baham`, `BAHAM_MEMORY_PACK=false` | Window-only control: BA-HAM's window, no memory reaches the model |
| F1 | `budgeted_retrieval` | Paper-faithful (as in v2) |
| F2 | `hiagent_paper` | Paper-faithful (as in v2) |
| F3 | `apc_paper` | Paper-faithful (as in v2) |
| L1 | `fixed_rag` | Legacy reimplementation of Budgeted Retrieval |
| L2 | `hiagent` | Legacy reimplementation of HiAgent |
| L3 | `agentic_plan_caching` | Legacy reimplementation of APC |

The legacy arms run unchanged legacy code under strict comparison mode, so they differ from F1–F3 only in the memory architecture. Each legacy/faithful pair (L*k*, F*k*) is the fidelity contrast for baseline *k*.

## 3. Hypotheses (confirmatory)

Differences are taken over paired task–seed instances.

- **D1 (fidelity changes the cost conclusion).** For each baseline *k*, the relative token saving of A0 against L*k* differs from that against F*k*: the interval for the difference in relative saving excludes 0.
- **D2 (fidelity changes the success conclusion).** For each baseline *k*, Δ success(A0 − L*k*) differs from Δ success(A0 − F*k*): the interval for the difference of differences excludes 0.
- **W1 (memory helps recall within the window).** Δ delayed recall(A0 − A1) has an interval lying entirely above 0.
- **W2 (memory does not hurt success within the window).** Δ success(A0 − A1) has a lower bound above −0.10.

The confirmatory family has 3 + 3 + 1 + 1 = 8 tests. Intervals are Bonferroni-adjusted to 99.375% in both stages. W1 and W2 use stage 1's A0; D1 and D2 use stage 2's A0.

## 4. Secondary analyses (reported, not confirmatory)

- The v2 hypotheses H1 and H2 recomputed against L1–L3 and against F1–F3. The question is whether the verdicts would differ had the legacy baselines been used.
- Δ tokens(A0 − A1).
- Mechanism logs as in v2, plus the legacy arms' cache hits and retrievals.
- A drift check. A0, F1, F2 and F3 are compared with their v2 means. A difference whose interval excludes 0 is reported as provider or model drift.

## 5. Design

Identical to the v2 registration (`docs/PREREGISTRATION_T1_T18_V2.md` §4), except for the arms above:

- tasks `data/tasks/long_horizon_forex_v2.jsonl`;
- seeds 0–2 (54 instances);
- balanced regime;
- strict comparison mode;
- `meta-llama/llama-3.3-70b-instruct` through OpenRouter, pinned to DeepInfra with fallback disabled;
- APC small model `meta-llama/llama-3.1-8b-instruct`;
- temperature 0.7, at most 2,048 output tokens;
- mock broker;
- the v2 controller checkpoint, pinned by hash;
- client timeout of 300 seconds, as recorded in the v2 deviations.

## 6. Analysis

Paired cluster bootstrap over task–seed instances: 2,000 replicates, seed 0. The difference-of-differences and relative-saving intervals are computed on the same draws. Listwise exclusion within each stage of any instance with an error row in any of that stage's arms; a stage is inconclusive if more than 20% of its instances are excluded. The analysis is fixed in `src/baham/prereg_v3_fidelity.py` (`analyze(..., stage="window" | "fidelity")`), with tests in `tests/test_prereg_v3_fidelity.py`. The run script is `scripts/run_preregistered_t1_t18_v3.sh window|fidelity`.

## 7. Exclusions, failures and resumes

As in v2 §7.

## 8. Development history (disclosed)

- The legacy baseline code is unchanged since the v1 run.
- The window-only switch (`BAHAM_MEMORY_PACK`) was added on 2026-10-20 on `research/novelty`, with tests (`tests/test_baham_window_only.py`).
- No setting was chosen by looking at T1–T18 outcomes beyond the published v1 and v2 aggregates.

## 9. Deviations

Stage 1 (`window`): launched 2026-10-21 08:07 UTC at commit d704e27 and finished at 11:24 UTC. All 108 cells completed with no error rows and no resumes, so all 54 instances were used. No deviations. Report: `docs/results/T1_T18_V3_window_report.md`.

Stage 2 (`fidelity`): launched 2026-10-21 15:21 UTC and finished at 20:39 UTC. All 378 cells completed with no error rows and no resumes, so all 54 instances were used. It ran at commit 52fd19f, which differs from the registration commit d704e27 only in documentation and thesis files; `git diff d704e27 52fd19f -- src tests scripts data/tasks` is empty. Report: `docs/results/T1_T18_V3_fidelity_report.md`.

The registered drift check flags BA-HAM's success as lower than in v2: −0.148, 95% interval −0.278 to −0.019. This is reported as found. It is one of eight drift contrasts, none of which was adjusted for multiplicity.

## Estimated cost

- Stage 1 (`window`): about 7M tokens, roughly US$1.
- Stage 2 (`fidelity`): about 95M tokens, roughly US$11–13. Most of it is the legacy arms, which keep the full transcript, and APC.

A one-task smoke test of both stages (development task d01, seed 0) ran without error on 2026-10-21. Its output is not part of the registered data.
