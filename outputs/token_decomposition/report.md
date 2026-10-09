# Token-gap decomposition: BA-HAM vs comparators

Source: `outputs/playground_forex_t01_t18__<architecture>/summary.json` (per-task steps from `suite_tasks`, per-step costs from `step_token_costs`).

Midpoint (Shapley) split of each comparator's extra tokens over the reference (BA-HAM) on matched tasks (both completed >0 steps):

| Comparator | Matched | Steps (ref/cmp) | Tokens/step (ref/cmp) | Token gap | Step effect | Per-step size effect | Shared-horizon gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Budgeted Retrieval | 18 | 72/70 | 1673/2265 | +38,077 | -3,937 (-10.3%) | +42,014 (+110.3%) | +26.5% |
| HiAgent | 18 | 72/70 | 1673/2288 | +39,698 | -3,960 (-10.0%) | +43,658 (+110.0%) | +27.3% |
| APC | 17 | 68/66 | 1674/2055 | +21,773 | -3,728 (-17.1%) | +25,502 (+117.1%) | +19.0% |

Retrieval profile on the same matched tasks:

| Architecture | Retrievals per step | Items per retrieval | Useful-memory ratio |
|---|---:|---:|---:|
| BA-HAM | 0.486 | 0.914 | 0.0389 |
| Budgeted Retrieval | 0.743 | 0.500 | 0.4583 |
| HiAgent | 0.800 | 1.000 | 0.0 |
| APC | 0.000 | 0.000 | 0.0 |

## Reading

- BA-HAM took **more** steps than Budgeted Retrieval (72 vs 70), so the step effect works *against* it; the entire saving (38,077 tokens) comes from smaller per-step context (1673 vs 2265 tokens/step). At equal length (shared horizon) Budgeted Retrieval still spends 26.5% more.
- BA-HAM took **more** steps than HiAgent (72 vs 70), so the step effect works *against* it; the entire saving (39,698 tokens) comes from smaller per-step context (1673 vs 2288 tokens/step). At equal length (shared horizon) HiAgent still spends 27.3% more.
- BA-HAM took **more** steps than APC (68 vs 66), so the step effect works *against* it; the entire saving (21,773 tokens) comes from smaller per-step context (1674 vs 2055 tokens/step). At equal length (shared horizon) APC still spends 19.0% more. Excluded (a side had 0 steps): t06_exposure_check.

## Caveats

- Single seed, temperature 0, one model; descriptive, not inferential.
- These artifacts predate two fixes: the BA-HAM-only policy-rule assist was on, and horizon enforcement was off (tasks ran 3-5 steps). Rerun under the pre-registered protocol before citing as evidence.
- A low useful-memory ratio with small per-step cost means BA-HAM mostly *omits* context (empty or index-only packs) rather than selecting better items; the decomposition separates that from early finishing but does not show the omitted context was unneeded.
