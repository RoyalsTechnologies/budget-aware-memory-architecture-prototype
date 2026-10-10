# Quality--cost Pareto analysis (store matrix)

Source: `outputs/store_matrix_robustness/marked_neutral/rows.csv`. Paired cluster bootstrap over 180 task instances (task, seed), 2000 replicates, seed 0. Intervals are 95% percentile intervals.

## Architectures

| Architecture | Tokens | Success | Delayed recall | Front (succ) | P(front, succ) | Front (recall) | P(front, recall) |
|---|---|---|---|:-:|---:|:-:|---:|
| No memory | 0.0 [0.0, 0.0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM (hybrid) | 121.6 [102.0, 142.0] | 0.0556 [0.0222, 0.0944] | 0.0556 [0.0222, 0.0944] | yes | 1.000 | yes | 1.000 |
| BA-HAM -plan cache | 121.6 [102.0, 142.0] | 0.0556 [0.0222, 0.0944] | 0.0556 [0.0222, 0.0944] | yes | 1.000 | yes | 1.000 |
| BA-HAM | 121.6 [102.0, 142.0] | 0.0556 [0.0222, 0.0944] | 0.0556 [0.0222, 0.0944] | yes | 1.000 | yes | 1.000 |
| BA-HAM -archive | 122.5 [102.6, 143.5] | 0.0556 [0.0222, 0.0944] | 0.0556 [0.0222, 0.0944] |  | 0.000 |  | 0.000 |
| BA-HAM -semantic | 364.4 [286.9, 448.6] | 0.0380 [0.0157, 0.0648] | 0.0421 [0.0171, 0.0718] |  | 0.000 |  | 0.000 |
| Budgeted Retrieval | 567.4 [495.3, 642.3] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] | yes | 1.000 | yes | 1.000 |
| Hybrid RAG | 576.5 [501.5, 652.0] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] |  | 0.000 |  | 0.000 |
| Summary-only | 701.6 [600.0, 805.8] | 0.9917 [0.9861, 0.9963] | 0.9933 [0.9889, 0.9970] | yes | 1.000 | yes | 1.000 |
| BA-HAM -controller | 846.6 [723.8, 971.5] | 0.9889 [0.9796, 0.9963] | 0.9944 [0.9898, 0.9981] |  | 0.270 | yes | 0.631 |
| Full context | 952.8 [814.6, 1095.5] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes | 1.000 | yes | 1.000 |

## Paired contrasts: BA-HAM (hybrid) minus comparator

Negative token deltas mean the headline is cheaper. An interval that excludes 0 is a difference the bootstrap supports at 95%.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | -831.2 [-955.4, -709.9] | -0.9444 [-0.9778, -0.9056] | -0.9444 [-0.9778, -0.9056] |
| Summary-only | -580.0 [-669.6, -493.3] | -0.9361 [-0.9667, -0.8991] | -0.9378 [-0.9689, -0.9004] |
| Budgeted Retrieval | -445.8 [-504.6, -388.6] | -0.9259 [-0.9574, -0.8888] | -0.9333 [-0.9644, -0.8967] |
| Hybrid RAG | -454.8 [-515.6, -395.7] | -0.9259 [-0.9574, -0.8888] | -0.9333 [-0.9644, -0.8967] |
| BA-HAM -controller | -725.0 [-832.8, -617.7] | -0.9333 [-0.9648, -0.8953] | -0.9389 [-0.9699, -0.9005] |
| BA-HAM -semantic | -242.8 [-311.1, -179.9] | 0.0176 [0.0074, 0.0296] | 0.0134 [0.0056, 0.0227] |

## How to read this

- An architecture on the front is not beaten on both cost and quality by any other.
- P(front) near 1 means that status is robust to resampling; near 0.5 means it is fragile.
- Several BA-HAM variants can coincide (identical points); ties are all non-dominated.
- No memory sits on the front only as the degenerate zero-cost, zero-quality corner.
- This is the deterministic store simulator: intervals reflect task-instance variation, not model sampling noise.
