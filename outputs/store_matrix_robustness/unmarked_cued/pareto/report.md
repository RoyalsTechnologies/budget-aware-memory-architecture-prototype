# Quality--cost Pareto analysis (store matrix)

Source: `outputs/store_matrix_robustness/unmarked_cued/rows.csv`. Paired cluster bootstrap over 180 task instances (task, seed), 2000 replicates, seed 0. Intervals are 95% percentile intervals.

## Architectures

| Architecture | Tokens | Success | Delayed recall | Front (succ) | P(front, succ) | Front (recall) | P(front, recall) |
|---|---|---|---|:-:|---:|:-:|---:|
| No memory | 0.0 [0.0, 0.0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM -plan cache | 229.8 [186.4, 278.9] | 0.9333 [0.9148, 0.9528] | 0.9604 [0.9492, 0.9720] | yes | 1.000 | yes | 1.000 |
| BA-HAM -archive | 405.5 [329.8, 487.9] | 0.8861 [0.8546, 0.9157] | 0.9070 [0.8791, 0.9327] |  | 0.000 |  | 0.000 |
| BA-HAM | 409.9 [332.3, 493.6] | 0.8861 [0.8546, 0.9157] | 0.9117 [0.8842, 0.9374] |  | 0.000 |  | 0.000 |
| BA-HAM -semantic | 409.9 [332.3, 493.6] | 0.8861 [0.8546, 0.9157] | 0.9117 [0.8842, 0.9374] |  | 0.000 |  | 0.000 |
| BA-HAM (hybrid) | 417.2 [338.5, 503.4] | 0.8667 [0.8361, 0.8963] | 0.8965 [0.8700, 0.9219] |  | 0.000 |  | 0.000 |
| Budgeted Retrieval | 451.3 [397.6, 506.3] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] | yes | 1.000 | yes | 1.000 |
| Hybrid RAG | 455.6 [401.6, 510.2] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] |  | 0.000 |  | 0.000 |
| Summary-only | 675.6 [569.0, 784.1] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM -controller | 783.0 [672.5, 897.6] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] |  | 0.000 |  | 0.000 |
| Full context | 865.3 [734.2, 1000.8] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] |  | 0.000 |  | 0.000 |

## Paired contrasts: BA-HAM (hybrid) minus comparator

Negative token deltas mean the headline is cheaper. An interval that excludes 0 is a difference the bootstrap supports at 95%.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | -448.2 [-519.7, -373.8] | -0.1333 [-0.1639, -0.1037] | -0.1035 [-0.1300, -0.0781] |
| Summary-only | -258.4 [-307.3, -209.6] | -0.1333 [-0.1639, -0.1037] | -0.1035 [-0.1300, -0.0781] |
| Budgeted Retrieval | -34.1 [-79.2, 11.4] | -0.1148 [-0.1435, -0.0880] | -0.0924 [-0.1176, -0.0687] |
| Hybrid RAG | -38.4 [-83.0, 7.3] | -0.1148 [-0.1435, -0.0880] | -0.0924 [-0.1176, -0.0687] |
| BA-HAM -controller | -365.9 [-423.3, -308.6] | -0.1148 [-0.1435, -0.0880] | -0.0924 [-0.1176, -0.0687] |
| BA-HAM -semantic | 7.3 [4.4, 10.5] | -0.0194 [-0.0287, -0.0111] | -0.0152 [-0.0226, -0.0083] |

## How to read this

- An architecture on the front is not beaten on both cost and quality by any other.
- P(front) near 1 means that status is robust to resampling; near 0.5 means it is fragile.
- Several BA-HAM variants can coincide (identical points); ties are all non-dominated.
- No memory sits on the front only as the degenerate zero-cost, zero-quality corner.
- This is the deterministic store simulator: intervals reflect task-instance variation, not model sampling noise.
