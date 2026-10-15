# Pre-registration: live T1_T18 memory-architecture comparison

**Registered:** 2026-10-09, before any confirmatory data was collected.
**Status:** registered, not yet run.
**Registration commit:** the commit that adds this file. The confirmatory run
must execute on that commit (or a later commit whose only changes are logged
under *Deviations* below), with a clean working tree; the run script refuses
otherwise.

The point of this document is to fix the hypotheses, the design, the analysis,
and the exclusion rules in advance, so the live result cannot be shaped after
the numbers are seen. The analysis code (`src/baham/prereg_analysis.py`) is
committed at registration and is part of this record.

## 1. Question

Under a fair live harness, does BA-HAM use fewer tokens than each baseline
while keeping task success within a pre-specified margin, and does that
conclusion survive removing the harness's workflow-steering heuristics?

## 2. Hypotheses

For each baseline B in {Budgeted Retrieval (`fixed_rag`), HiAgent (`hiagent`),
APC (`agentic_plan_caching`)}, with Delta = BA-HAM minus B over paired task
instances:

- **H1 (cost).** Delta tokens < 0: the adjusted interval for mean Delta tokens
  lies entirely below 0.
- **H2 (non-inferior quality).** Delta success > -0.10: the lower bound of the
  adjusted interval for mean Delta success exceeds -0.10. The margin (0.10,
  i.e. at most one task in ten) is fixed here and not revisited.
- **H3 (steering robustness).** No contrast in H1 or H2 changes sign between
  the steering-on and steering-off arms with both arms' 95% intervals excluding
  0.

**Headline claim** ("BA-HAM is cheaper at non-inferior quality than B") is
supported for B only if H1 and H2 both hold in *both* arms. H3 failing is
reported as a finding that the ranking depends on harness steering.

We make no superiority claim on success; a success advantage, if observed, is
exploratory.

## 3. Design

| Factor | Levels |
|---|---|
| Architecture | `baham`, `fixed_rag`, `hiagent`, `agentic_plan_caching` |
| Task | the 18 tasks in `data/tasks/long_horizon_forex.jsonl` |
| Seed (repeat) | 0, 1, 2 |
| Arm | `steering_on` (`BAHAM_HARNESS_STEERING=true`), `steering_off` (`false`) |

Held constant for every cell:

| Setting | Value |
|---|---|
| Budget regime | balanced |
| Sampling temperature | 0.7 (`AGENT_TEMPERATURE`) |
| Horizon enforcement | on (`BAHAM_ENFORCE_HORIZON=true`): 40 steps for T1-T17, 50 for T18 |
| Rule-restatement gate | off (`BAHAM_RULE_GATE=false`) |
| BA-HAM policy-rule assist | off (default) |
| Orders | disabled (dry-run) |
| Orchestrator | langgraph |
| Model | fixed by the experimenter *before* the run and recorded in the protocol card; not changed mid-run |

Temperature 0.7 is chosen so that seeds are genuine independent samples; at
temperature 0 repeats are near-identical and intervals would be spuriously
narrow.

**Size and compute.** 4 x 18 x 3 = 216 episodes per arm, 432 total. With
horizon enforcement each episode runs about 40 model calls, so roughly 17,000
calls in total. At 5-10 s per call on a local model this is 24-48 hours of
wall time; the run is resumable (`--resume`) and should be executed in a
persistent shell.

### Task-file provenance (disclosed limitation)

The task file was lost and rebuilt on 2026-10-09 (see
`data/tasks/long_horizon_forex.RECONSTRUCTED.md`): T1-T3 are the authentic
originals; T4-T18 are reconstructions. The run uses the task file *as
registered*; its SHA-256 is recorded in the protocol card and any edit to it
after registration is a deviation. Results from this run are not comparable
with the pre-loss artifacts in `outputs/playground_forex_t01_t18__*`.

## 4. Outcomes

- **Primary:** task success (all final-answer success checks pass AND delayed
  recall of the early facts is complete), per episode.
- **Secondary:** delayed recall, total tokens, tokens per step.

## 5. Analysis (fixed)

Run `baham prereg-analysis` (code as committed at registration) with:

- resampling unit: the task instance (task_id, seed), resampled identically
  for every architecture and arm (paired cluster bootstrap);
- 2,000 replicates, bootstrap seed 0, percentile intervals;
- confirmatory family: 3 baselines x {tokens, success} = 6 contrasts per arm,
  Bonferroni-adjusted to 99.17% intervals for H1/H2;
- H3: difference-in-differences of each contrast between arms, plus the sign
  rule above;
- descriptive only: per-architecture means with 95% intervals, the token-gap
  decomposition (`baham token-decomposition`) on each arm.

## 6. Exclusions and failures

- Upstream errors are retried by the client (429 and 5xx with backoff). A task
  that still fails is recorded as an `error` row.
- An interrupted or partially failed run may be resumed with `--resume`, which
  retries only errored or missing cells. At most **three** resumes per arm;
  the count is reported.
- After resumes, any instance (task, seed) with an error for *any*
  architecture in *any* arm is excluded from *all* comparisons (listwise). The
  number of excluded instances is reported. If more than 20% of instances are
  excluded, the run is reported as **inconclusive** and no confirmatory claim
  is made.
- No other exclusions. Episodes are not dropped for low quality, long runtime,
  or unexpected answers.

## 7. Stages

1. **Pilot** (`scripts/run_preregistered_t1_t18.sh pilot`): 2 tasks x seed 0,
   both arms, to validate the pipeline and measure seconds per call. Pilot data
   is never part of the confirmatory analysis.
2. **Confirmatory** (`scripts/run_preregistered_t1_t18.sh confirmatory`): the
   full design above, on a clean tree at the registration commit.

## 8. What would falsify the claims

- H1 fails: BA-HAM is not reliably cheaper than a baseline under a fair,
  horizon-enforced harness. The store-matrix efficiency result would then not
  transfer to the live loop.
- H2 fails: BA-HAM's savings cost more than one task in ten of success against
  a baseline; the quality-cost claim is then a trade-off, not non-inferiority.
- H3 fails: rankings depend on harness steering, so live comparisons in this
  harness measure steering-model interaction rather than memory alone.

All three outcomes are reported, whichever way they fall.

## 9. Deviations

Any change after registration (task file, prompts, code paths exercised by the
run, parameters above) is logged here with date and reason before the
confirmatory analysis is read.

- **D1 (2026-10-09, pilot only; no confirmatory data exists).** The pilot ran
  `qwen2:1.5b` on local Ollama (CPU, no GPU on this machine) and was stopped
  after 26 minutes, before it finished one episode. The Ollama server log shows
  every long-horizon prompt pinned at 4,089-4,094 tokens with `truncated = 1`:
  Ollama's default 4,096-token window was silently dropping the front of each
  prompt. No pilot data is used. The client now raises an error when an Ollama
  reply reports a prompt at the context cap (`baham.llm`), so a clipped call
  becomes a recorded `error` row instead of a silent bad step. Separately, at
  about 45 s per call the CPU rate puts the full design at about nine days.
  The model and hardware for the confirmatory run will be fixed in D2, before
  any confirmatory data is collected. The earlier `T1_T18` table was produced
  with `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter, not with the
  local model.
- **D2 (2026-10-09, before any confirmatory data).** Model fixed as
  `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter, the model of the
  existing `T1_T18` table, so the confirmatory run tests the same model. No GPU
  is available for local inference. Hosted free endpoints can be rate-limited
  or briefly unavailable; this is handled by the client's 429/5xx retries and
  the error-row, resume and exclusion rules in section 6, which are unchanged.
  The pilot is rerun on this model before the confirmatory stage.
- **D3 (2026-10-09, harness bug found by the pilot; no confirmatory data).**
  The rerun pilot showed `baham` ending T1 after 4 steps while every baseline
  ran the full 40. BA-HAM's "finish-once" hard stop (stop after a finish nudge
  once evidence looks complete) ignored the horizon floor, so under
  `BAHAM_ENFORCE_HORIZON=true` BA-HAM alone could end early, cutting its token
  cost and failing the delayed-recall horizon by construction. The hard stop
  now never fires while the horizon floor is open. Runs without a horizon
  floor (all committed artifacts) are unaffected. Pilot data from before the
  fix is archived as `pilot_aborted_hardstop_D3` and not used.
- **D4 (2026-10-09, pilot; no confirmatory data).** The free endpoint returned
  a sustained `503 Service temporarily unavailable` that outlasted the client's
  ~30 s retry budget, discarding a partly run episode. The client now retries
  429/5xx up to 8 attempts with exponential backoff capped at 60 s (~3 min).
  Section 6's error, resume and exclusion rules are unchanged.
- **D5 (2026-10-09, pilot; no confirmatory data).** The D3 fix was off by one:
  BA-HAM's hard stop fired at the floor step itself, so BA-HAM ran 39 steps and
  never wrote its final report (auto-assembled answer, 4/6 checks) while the
  baselines finished at step 40 (6/6). The hard stop now waits until after the
  floor step, giving BA-HAM the same finish turn. An end-to-end test under both
  orchestrators asserts BA-HAM's last action is `finish` at the floor step. The
  affected pilot episode is archived in `pilot_invalid_offbyone_D5` and re-run.
- **D6 (2026-10-09, pilot; no confirmatory data).** A `Connection reset by
  peer` mid-response escaped the client's retry loop (only HTTP 429/5xx were
  retried), discarding a partly run episode. Mid-response connection drops
  (reset, aborted, broken pipe, dropped HTTP response) now use the same
  backoff; a refused connection still fails immediately. Section 6 unchanged.
- **D7 (2026-10-09, pilot; no confirmatory data).** Every architecture failed
  T2 at 3/6 checks. The shared phase checklist required one `get_rsi` call
  because T2 names its two pairs in one clause ("get_rsi for EUR_USD and
  GBP_USD") rather than saying "one get_rsi call per pair". After the EUR_USD
  call the steering rewrote the GBP_USD call to `get_prices`, then auto-finished
  every later tool call. BA-HAM's own finish nudge reads the same count in both
  arms. The checklist now counts the pairs named in a `get_rsi`/`get_candles`
  clause; only T2 changes. The four T2 pilot episodes run before the fix
  are archived in `pilot_invalid_t02_checklist_D7` and re-run. The published
  `T1_T18` table shows the same 3/6 signature for the three baselines on T2;
  the manuscript now discloses this.
- **D8 (2026-10-09, pilot; no confirmatory data).** OpenRouter also reports
  upstream outages as an `error` object inside an HTTP 200 body. That path still
  used a ~1 min linear backoff, so a 503 discarded an episode despite D4. It now
  uses the same exponential backoff (~3 min). Section 6 unchanged.
- **D9 (2026-10-09, pilot; no confirmatory data).** Upstream 503 outages on the
  free endpoint outlasted ~3 min of backoff. Re-running a lost episode costs up
  to 40 calls, waiting costs only wall time, so the client now backs off for
  ~12 min (12 attempts, cap 120 s). Section 6 unchanged.
- **D10 (2026-10-09, before any confirmatory data; supersedes D2).** The free
  OpenRouter tier caps this account at 1,000 calls/day (about 18 days for the
  ~17,500-call design). The experimenter chose local inference instead. Model
  fixed as `llama3.2-3b-64k`: `llama3.2:3b-instruct-q4_K_M` with a 65,536-token
  window (`scripts/ollama/Modelfile.llama3.2-3b-64k`). The window is required:
  with steering off, baseline prompts reached ~40k tokens in the pilot, beyond
  `qwen2:1.5b`'s 32k limit. CPU benchmark (Intel i9-9880H, 32 GB): ~32 tok/s
  cold prompt processing; ~34 s for a cached-prefix step at 19k context. A new
  pilot on this model precedes the confirmatory stage. The Nemotron pilot (12 of
  16 episodes) is kept as `pilot_nemotron_D2` for reference and is not used.
  This model differs from the published `T1_T18` table (Nemotron); results are
  reported as a separate, pre-registered experiment.

- **D11 (2026-10-10, during the confirmatory stage; no confirmatory result has
  been read).** About six hours into the confirmatory run, the MetaTrader 5
  terminal lost its broker session ("Terminal: Authorization failed"). The
  bridge port stayed open, so every later episode failed at connection as an
  infrastructure error: 284 error rows against 42 completed episodes. These are
  not quality failures; under section 6 they are recorded as errors and retried
  on resume. Restarting the bridge container restored authorisation without any
  change of account or credentials. Because such session drops recur on a
  schedule unrelated to the experiment, a resume made *solely* because of a
  verified MT5 authorisation failure, after the bridge has been restarted and
  authorisation re-verified, is logged with its time but is not counted toward
  the three-resume limit. Every other resume still counts. The listwise
  exclusion rule and the 20 per cent inconclusive threshold are unchanged. An
  automated supervisor now detects authorisation failures within about a
  minute, so a future drop costs a few error rows rather than hundreds.
- **D12 (2026-10-10, during the confirmatory stage; no confirmatory result has
  been read).** At about 13:18 UTC the Docker virtual machine hosting the MT5
  bridge stopped, leaving the Docker daemon unresponsive. The running episode
  blocked on a bridge call and no episode completed for about 40 minutes. The
  run was stopped, Docker was restarted, the bridge container was restarted and
  MT5 authorisation was verified before resuming. D11's exemption is extended
  to this class of failure: a resume made solely because the bridge or the
  Docker VM was verifiably unavailable (Docker daemon not responding within 20
  s, or the bridge container not healthy), after the service has been restored
  and authorisation verified, is logged but not counted toward the three-resume
  limit. Under the original rule this resume would have been the second counted
  resume of the steering-on arm; that count is reported. Resumes for any other
  reason still count, and the exclusion and inconclusive rules are unchanged.
  The supervisor now checks Docker and bridge health every minute and recovers
  this class of failure automatically.
- **D13 (2026-10-12, during the confirmatory stage; written up after the run,
  from events logged at the time in `supervisor.log`).** A host reboot at about
  11:12 UTC, after 13 of the 216 steering-off episodes, auto-updated the Ollama
  server from 0.40.2 to 0.40.3. The model weights (`sha256:dde5aa3f…`), the
  65,536-token context and the sampling temperature were unchanged, and the
  protocol card, which records model and provider but not server version,
  still matched. The remaining 203 steering-off episodes ran on 0.40.3. The
  change is a server patch release and is not expected to affect sampling, but
  it is disclosed because it falls inside one arm.
- **D14 (2026-10-12 to 2026-10-14; written up after the run, from events logged
  at the time).** Operating events that the registration did not anticipate:
  (a) Two resumes on 2026-10-13 (08:07 and 15:04 UTC) followed a host sleep
  during which the MT5 bridge became unresponsive although Docker still
  reported it healthy; the bridge was verified unavailable by a failed probe,
  restarted and re-authorised, so they were logged under D12. Their root cause
  was the host sleeping, which a strict reading would count; under that
  reading the steering-off arm used five resumes rather than three.
  (b) On 2026-10-13 at 05:09 UTC the supervisor restarted the bridge because
  its container health check failed during a slow MT5 call; the D12 criterion
  ("bridge container not healthy") was literally met, so the resume is not
  counted, but the bridge was not in fact down and one in-progress episode was
  discarded and later re-run. The supervisor was changed to act only after four
  consecutive failed checks.
  (c) A voluntary stop on 2026-10-12 at 10:13 UTC to restart a bridge whose
  Wine process was consuming CPU, with the bridge still available, is counted.
  (d) The run was frozen in place (SIGSTOP/SIGCONT) five times, by the operator
  or automatically on low battery; the process continued afterwards, so these
  are pauses, not resumes. A temporary CPU cap on the bridge container on
  2026-10-12 stalled one episode for about five minutes and was removed; no
  episode failed.
  (e) One steering-on episode reached the 3,600 s model timeout after a runaway
  generation of about 12,700 tokens; it was recorded as an error row and
  retried on the next resume, as section 6 provides.
  Every error row was retried; the final analysis used all 54 instances with
  none excluded, so none of these events changed the analysed data set.
- **D15 (2026-10-10 05:44 UTC, during the confirmatory stage; written up after
  the run).** Commit `6d6e0b8` changed `src/` and `tests/` while the run was in
  progress: it added optional `evidence_style` and `query_style` arguments to
  the deterministic store simulator (`store_matrix.py`) and the matching flags
  to the `store-matrix` CLI subcommand, with tests, for the robustness study of
  the thesis. The live evaluation path (`forex-eval`) does not import
  `store_matrix` (the CLI imports it lazily inside that subcommand only), the
  defaults reproduce the earlier behaviour exactly, and the protocol card's
  resume check (model and task-file hashes) was unaffected. Resumes after this
  commit therefore ran code that differed from commit `0c3e0ac` only in modules
  the live run does not execute.

### Resume ledger (confirmatory stage)

The run completed on 2026-10-15 at 00:35 UTC: 432 of 432 episodes, no error
rows, 54 of 54 instances used. Counted resumes: steering on 2 of 3; steering
off 3 of 3 under D11/D12 (5 under the strict reading of D14a).

| Time (UTC) | Arm in progress | Cause | Counted toward the limit |
|---|---|---|---|
| 10-10 04:40 | steering on | Host reboot | Yes, steering on #1 |
| 10-10 10:19 | steering on | MT5 authorisation drop (D11) | No |
| 10-10 13:38 | steering on | Docker VM outage (D12) | No (would have been #2 under the original rule) |
| 10-10 13:50 | steering on | Operator error: the run was stopped while its supervisor was being replaced | Yes, steering on #2 |
| 10-10 19:29 | steering on | MT5 authorisation drop (D11) | No |
| 10-11 20:35 | steering on | MT5 authorisation drop; the run fast-failed its remaining cells (D11) | No |
| 10-11 21:26 | steering on | MT5 authorisation drop (D11) | No |
| 10-12 02:54 | steering off | Bridge unresponsive (IPC timeouts) (D12) | No |
| 10-12 10:15 | steering off | Voluntary bridge restart, bridge available (D14c) | Yes, steering off #1 |
| 10-12 11:16 | steering off | Host reboot (D13) | Yes, steering off #2 |
| 10-13 04:29 | steering off | Power loss: battery drained, host shut down | Yes, steering off #3 |
| 10-13 05:11 | steering off | Supervisor false positive on container health (D12, D14b) | No |
| 10-13 08:07 | steering off | Host sleep left the bridge unresponsive (D12, D14a) | No (yes under strict reading) |
| 10-13 15:04 | steering off | Host sleep left the bridge unresponsive (D12, D14a) | No (yes under strict reading) |
| 10-13 19:01 | steering off | MT5 authorisation drop (D11) | No |
| 10-13 20:46 | steering off | MT5 authorisation drop (D11) | No |
| 10-14 06:20 | steering off | MT5 authorisation drop (D11) | No |
| 10-14 07:55 | steering off | MT5 authorisation drop (D11) | No |
| 10-14 20:53 | steering off | MT5 authorisation drop (D11) | No |

