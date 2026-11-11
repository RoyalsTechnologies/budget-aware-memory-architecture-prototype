# Registered contrasts under task-level resampling (exploratory, not registered)

BA-HAM minus baseline, 99.17% percentile intervals, 2,000 replicates, seed 0. The registered unit is the task-seed instance; the alternative keeps all seeds of a task together.

## Second run (Llama-3.3-70B): 54 instances, 18 tasks

| Baseline | Δ success, instance unit | H2 | Δ success, task unit | H2 | Δ tokens, task unit | H1 |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | +0.000 [-0.204, +0.222] | fails | +0.000 [-0.241, +0.241] | fails | -3361 [-4848, -2051] | holds |
| HiAgent | +0.148 [-0.012, +0.315] | holds | +0.148 [+0.000, +0.315] | holds | -36710 [-39961, -33904] | holds |
| APC | +0.185 [-0.056, +0.407] | holds | +0.185 [-0.056, +0.444] | holds | -360959 [-406049, -328419] | holds |

## Fourth run (Qwen3-235B): 47 instances, 18 tasks

| Baseline | Δ success, instance unit | H2 | Δ success, task unit | H2 | Δ tokens, task unit | H1 |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | +0.489 [+0.319, +0.681] | holds | +0.489 [+0.208, +0.759] | holds | -3103 [-4667, -1627] | holds |
| HiAgent | +0.213 [+0.007, +0.426] | holds | +0.213 [-0.023, +0.439] | holds | -43280 [-47200, -40594] | holds |
| APC | -0.064 [-0.277, +0.128] | fails | -0.064 [-0.316, +0.168] | fails | -281092 [-331846, -240317] | holds |

