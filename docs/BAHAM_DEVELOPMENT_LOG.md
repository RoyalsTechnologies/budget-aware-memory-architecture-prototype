# BA-HAM development log

BA-HAM is developed only on `data/tasks/dev_forex.jsonl`: six forex tasks whose instruments, rules, numbers and phrasing are disjoint from the T1–T18 evaluation suite. `tests/test_dev_tasks_disjoint.py` enforces this. T1–T18 is not used for any development decision, so a later registered run on T1–T18 stays a genuine held-out test.

Every development run uses strict comparison mode, the mock broker, and BA-HAM only.

## 2026-10-16: report window, action ledger, recall timing

### Diagnosis

The diagnosis comes from strict-mode pilots (3B and 8B models, task t10) and is read from logs only.

| # | Failure | Evidence |
|---|---|---|
| 1 | No architecture finished | After one early refusal, nothing told the agent when finishing becomes possible |
| 2 | BA-HAM repeated its own tool calls | 8B: 14 × `account_summary`, 22 × `get_prices`. Its context window shows only the latest tool result |
| 3 | BA-HAM's fact index reached the prompt only at step ≥ max_steps − 1 | So it was missing when the report was first accepted |

### Changes

1. **Shared agent loop, every architecture, strict mode.** The step prompt states the protocol fact "(the final report is accepted from step F)". It is identical for all architectures and tested in `tests/test_fairness.py`.
2. **BA-HAM action ledger.** This is a memory mechanism, recorded on BA-HAM's write path from its own tool calls. The memory pack carries one line, "Memory, actions so far: …": each tool with its arguments and the steps it ran, grouped and capped at 8 entries. It states facts only and gives no instruction. It is charged to BA-HAM's tokens like any prompt text.
3. **BA-HAM recall timing.** The retrieval policy issues the recall query, which puts the fact index in the pack, from the step before the report is accepted (F − 1) and immediately after a refused finish. Before, it fired only at max_steps − 1. The step position is the same information every architecture sees in its step prompt.

### Rejected change

Telling BA-HAM which goal phases remain, by parsing "Phase A/B …" from the goal text. That would couple BA-HAM to the benchmark's formatting, which is the kind of dependence the robustness test (thesis §4.4.1) showed invalidates results.

### Result on the 3B model (llama3.2-3b-64k, dev tasks, floor 20 / limit 25)

| Measure | Value |
|---|---|
| Tasks finished | 0 / 6 |
| Finish attempts | 0 |
| Repeated tool calls | 16–21 per task |
| Delayed recall | 0 |
| Mean tokens | 43,676 |

The model completed both work phases in two steps, then drifted. It invented tools, placed an order the rule forbade, and repeated `account_summary` while the ledger listed it. It never attempted to finish. The 3B model does not use the memory it is given, so changes to BA-HAM cannot be judged on it. The "before" 3B run failed for configuration reasons (no `.env` in the worktree) and was not repeated.

### Result on the 8B model (llama3 8B, `llama3-8b-8k`, dev tasks, floor 20 / limit 25)

BA-HAM at commit c9fe31c ("before") against commit 2d5b7d2 ("after"), same six development tasks, one run each.

| Measure | Before | After |
|---|---|---|
| Tasks finished (and succeeded) | 0 / 6 | 1 / 6 (d04) |
| Finish attempts | 0 | 1 |
| Repeated tool calls per task | 16–22 | 12–21 |
| Delayed recall | 0 / 6 | 1 / 6 |
| Mean tokens | 38,460 | 41,483 (+7.9%) |

The changes help slightly and cost slightly more tokens (the ledger line is charged to BA-HAM). The 8B model still ignores most of what its memory pack offers, so it cannot carry a registered test either.

## 2026-10-16: hosted 70B model, development pilots only

Model `meta-llama/llama-3.3-70b-instruct` via OpenRouter (DeepInfra, FP8, fallbacks off), strict mode, mock broker, dev tasks only. These are functional checks of the four comparison architectures before registration, not results.

| Dev task | Architecture | Finished | Success | Delayed recall | Tokens |
|---|---|---|---|---|---|
| d03 | BA-HAM | yes (step 20) | yes | 1 | 30,023 |
| d03 | Budgeted Retrieval | yes (step 20) | no | 0 | 30,970 |
| d03 | HiAgent | yes (step 20) | yes | 1 | 42,724 |
| d03 | APC | yes (step 20) | yes | 1 | 132,453 |
| d01–d02 (CLI smoke, seed 0) | all four | yes | 2 / 2 each | 2 / 2 each | means 31,425 / 38,995 / 50,314 / 141,580 |

All four architectures complete episodes on the 70B model without errors (APC no longer overflows the context as it did at 8K), so the registered v2 run uses it. No BA-HAM change was made after these pilots.
