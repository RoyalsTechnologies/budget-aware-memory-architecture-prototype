# Quality--cost Pareto analysis (store matrix)

Source: `outputs/store_matrix_robustness/unmarked_neutral/rows.csv`. Paired cluster bootstrap over 180 task instances (task, seed), 2000 replicates, seed 0. Intervals are 95% percentile intervals.

## Architectures

| Architecture | Tokens | Success | Delayed recall | Front (succ) | P(front, succ) | Front (recall) | P(front, recall) |
|---|---|---|---|:-:|---:|:-:|---:|
| No memory | 0.0 [0.0, 0.0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM -plan cache | 187.8 [144.2, 236.8] | 0.0454 [0.0194, 0.0759] | 0.0463 [0.0194, 0.0783] | yes | 1.000 | yes | 1.000 |
| BA-HAM -archive | 347.4 [272.3, 429.2] | 0.0454 [0.0194, 0.0759] | 0.0463 [0.0194, 0.0783] |  | 0.000 |  | 0.000 |
| BA-HAM | 351.6 [275.3, 435.0] | 0.0454 [0.0194, 0.0759] | 0.0463 [0.0194, 0.0783] |  | 0.000 |  | 0.000 |
| BA-HAM -semantic | 351.6 [275.3, 435.0] | 0.0454 [0.0194, 0.0759] | 0.0463 [0.0194, 0.0783] |  | 0.000 |  | 0.000 |
| BA-HAM (hybrid) | 355.1 [278.1, 440.6] | 0.0454 [0.0194, 0.0759] | 0.0468 [0.0194, 0.0796] |  | 0.000 | yes | 0.628 |
| Budgeted Retrieval | 444.1 [391.2, 498.2] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] | yes | 0.908 | yes | 0.908 |
| Hybrid RAG | 445.9 [392.9, 500.4] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] |  | 0.091 |  | 0.091 |
| Summary-only | 675.6 [569.0, 784.1] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM -controller | 775.1 [664.0, 889.0] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] |  | 0.000 |  | 0.000 |
| Full context | 865.3 [734.2, 1000.8] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] |  | 0.000 |  | 0.000 |

## Paired contrasts: BA-HAM (hybrid) minus comparator

Negative token deltas mean the headline is cheaper. An interval that excludes 0 is a difference the bootstrap supports at 95%.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | -510.2 [-583.2, -434.0] | -0.9546 [-0.9806, -0.9241] | -0.9532 [-0.9806, -0.9204] |
| Summary-only | -320.5 [-370.7, -269.6] | -0.9546 [-0.9806, -0.9241] | -0.9532 [-0.9806, -0.9204] |
| Budgeted Retrieval | -89.0 [-134.7, -43.6] | -0.9361 [-0.9620, -0.9046] | -0.9421 [-0.9682, -0.9106] |
| Hybrid RAG | -90.8 [-135.5, -45.2] | -0.9361 [-0.9620, -0.9046] | -0.9421 [-0.9682, -0.9106] |
| BA-HAM -controller | -420.0 [-478.7, -361.4] | -0.9361 [-0.9620, -0.9046] | -0.9421 [-0.9682, -0.9106] |
| BA-HAM -semantic | 3.5 [1.1, 6.1] | 0.0000 [0.0000, 0.0000] | 0.0005 [0.0000, 0.0014] |

## How to read this

- An architecture on the front is not beaten on both cost and quality by any other.
- P(front) near 1 means that status is robust to resampling; near 0.5 means it is fragile.
- Several BA-HAM variants can coincide (identical points); ties are all non-dominated.
- No memory sits on the front only as the degenerate zero-cost, zero-quality corner.
- This is the deterministic store simulator: intervals reflect task-instance variation, not model sampling noise.
