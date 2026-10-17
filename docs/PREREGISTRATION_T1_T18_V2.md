# Pre-registration: T1–T18 v2 (paper-faithful baselines, strict comparison)

Status: REGISTERED 2026-10-16, before any v2 confirmatory episode was run. The commit that adds this status is the registration; the protocol card frozen at launch (`outputs/prereg_t1_t18_v2/confirmatory/protocol_card.json`) records that commit, the task-file hash, this document's hash and the controller-checkpoint hash. Deviations after registration are logged in §9 with date and reason.

## 1. Question

Can budget-aware memory management (BA-HAM) achieve substantial token savings while preserving agent success, relative to paper-faithful versions of Budgeted Retrieval (RAG), HiAgent and Agentic Plan Caching, in a live tool-using agent?

## 2. Hypotheses (confirmatory)

For each baseline b ∈ {Budgeted Retrieval, HiAgent, APC}, with differences taken as BA-HAM minus b over paired task–seed instances:

- **H1 (cost).** BA-HAM consumes fewer total tokens per episode. H1 holds for b when the adjusted interval for Δ tokens lies entirely below 0.
- **H2 (quality).** BA-HAM's task success is non-inferior. H2 holds for b when the lower bound of the adjusted interval for Δ success exceeds −0.10.

The headline claim, "substantial savings while preserving success", is supported for baseline b only if both H1 and H2 hold for b.

## 3. Secondary analyses (reported, not confirmatory)

- **Relative saving.** The relative token saving, 1 − mean(tokens_BA-HAM) / mean(tokens_b), with a paired bootstrap interval. A saving whose interval lies entirely above 30% is described as "substantial".
- **Delayed recall.** Δ delayed recall per baseline (non-inferiority margin 0.10).
- **Window ablation.** BA-HAM with `BAHAM_CONTEXT_WINDOW=false` (full transcript) against BA-HAM, on tokens, success and delayed recall, plus the ablation's own relative saving against each baseline. This measures the share of the saving due to the context window.

The secondary analyses are fixed in `src/baham/prereg_v2_secondary.py`. They use the same resampling unit, replicates, seed and adjusted (99.17%) level as the confirmatory family. The ablation comparisons additionally drop instances on which the ablation errored.
- **Mechanism logs.** HiAgent subgoals and summaries, APC hit rate and template writes, retrieval counts, BA-HAM ledger and index use.

## 4. Design

| Item | Setting |
|---|---|
| Tasks | `data/tasks/long_horizon_forex_v2.jsonl`: T1–T18, identical to the original suite except that `max_steps` = horizon floor + 5 (45; 55 for T18) |
| Architectures | `baham`, `budgeted_retrieval`, `hiagent_paper`, `apc_paper` (`PAPER_COMPARISON_ARCHITECTURES`); secondary arm `baham` with the window ablation |
| Seeds | 0, 1, 2 (54 task–seed instances) |
| Budget regime | balanced |
| Horizon floor | each task's `memory_required_at` (40; 50 for T18) |
| Comparison mode | strict (`BAHAM_STRICT_COMPARISON=true`): the model's own answer is scored; no steering, hints, salvage, rule gate or BA-HAM-only nudges; identical tool output for every architecture; the step prompt states when the report is accepted |
| Model | `meta-llama/llama-3.3-70b-instruct` via OpenRouter, pinned to the DeepInfra provider (FP8) with fallbacks disabled |
| APC small model | `meta-llama/llama-3.1-8b-instruct` (DeepInfra) — the paper's small planner |
| Temperature | 0.7 for the agent (`AGENT_TEMPERATURE`); 0 for APC's auxiliary calls (paper B.2); the HiAgent summariser uses the agent temperature |
| Output cap | `AGENT_MAX_TOKENS=2048` for every call |
| BA-HAM controller | the learned controller checkpoint `outputs/rl/baham_policy.json` (trained 2026-09-27, before this study; utility fallback), copied into the run directory at launch and pinned by `BAHAM_RL_CHECKPOINT`; its SHA-256 is on the protocol card |
| Execution | `scripts/run_preregistered_t1_t18_v2.sh`: one process per architecture and one for the ablation, each writing its own shard; the primary shards are merged into one `summary.json` before the analysis. Architectures share no state; the APC plan cache is per seed and lives in APC's shard |
| Analysis interpreter | the project virtualenv (`.venv`, Python 3.14) |
| Broker | mock MT5 client with the live tool schemas (`MT5_MOCK=true`). Rationale: the question concerns memory, not market data. The live bridge caused most interruptions and deviations in the v1 run |

## 5. Outcomes

- **Success.** The episode finished explicitly and every success check passed, scored on the model's own final answer with whole-token currency matching.
- **Delayed recall.** The balance and currency checks, scored the same way.
- **Tokens.** The total charged tokens of every LLM call made for the episode, including auxiliary calls (HiAgent summaries, APC keyword, planner, adapter and filter).

## 6. Analysis

The analysis is fixed in `src/baham/prereg_analysis.py`:

- paired cluster bootstrap over task–seed instances, 2,000 replicates, seed 0;
- Bonferroni adjustment across the confirmatory family of 3 baselines × 2 hypotheses, giving 99.17% intervals.

## 7. Exclusions, failures and resumes

- **Client retries.** Upstream errors (429, 5xx, network) are retried by the client. A task that still fails is recorded as an `error` row.
- **Resumes.** A resume retries error rows only. At most three counted resumes are allowed for the run. Resumes caused solely by provider outages are logged and not counted.
- **Listwise exclusion.** Any instance with an error row for any architecture is excluded from all comparisons. If more than 20% of instances are excluded, the run is reported as inconclusive.
- **No other exclusions.**

## 8. Development history (disclosed)

BA-HAM was developed only on `data/tasks/dev_forex.jsonl` (disjoint from T1–T18 by test); see `docs/BAHAM_DEVELOPMENT_LOG.md`. No v2 setting was chosen by looking at T1–T18 outcomes under v2. Before registration the four architectures were piloted with the registered model on development tasks d01–d03 only, as functional checks (logged in the development log); no BA-HAM change followed them. The v1 confirmatory results (legacy baselines, 3B model) are reported separately and are not pooled with v2.

## 9. Deviations

Run: launched 2026-10-16 10:31 UTC at commit 436603e; finished 18:44 UTC; 270/270 cells, 0 error rows; 54/54 instances used (none excluded). Ledger: `outputs/prereg_t1_t18_v2/resume_ledger.txt`.

- **V1 (infrastructure, provider hang).** From about 12:10 UTC the BA-HAM, HiAgent and APC shards each sat on one OpenRouter request for over an hour, because the client timeout came from `.env` (`LLM_TIMEOUT=3600`, set for local Ollama). The three processes were stopped at 13:20 UTC. In-progress cells were discarded and completed cells kept. All later passes ran with `LLM_TIMEOUT=300`. This is a client setting, not a registered condition. It changes no prompt, model, decoding or scoring.
- **V2 (provider errors).** DeepInfra returned HTTP 520 on several requests (the client retries 500/502/503/504 but not 520), and some requests exceeded the 300 s timeout. Each became an error row and was retried on resume, as §7 specifies.
- **V3 (resumes).** Counted resume #1: the Mac ran on battery from about 13:00 UTC, and a battery guard stopped all shards at 15% (14:02 UTC); the run resumed on mains power at 14:40 UTC. Uncounted provider-outage resume: 18:19 UTC, retrying 8 error cells (HTTP 520 and timeouts). Total counted resumes: 1 of the 3 allowed.
- **Recording note (no effect on results).** The per-episode trace files record `temperature: 0.0` because the trace field defaults to 0 and is never set. The model calls themselves use `AGENT_TEMPERATURE`, which the run script exports as 0.7, and every shard manifest records `agent_temperature: 0.7`.
