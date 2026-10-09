# Quality--cost Pareto analysis (store matrix)

Source: `outputs/publication_hybrid_external_ablations_seed10/rows.csv`. Paired cluster bootstrap over 180 task instances (task, seed), 2000 replicates, seed 0. Intervals are 95% percentile intervals.

## Architectures

| Architecture | Tokens | Success | Delayed recall | Front (succ) | P(front, succ) | Front (recall) | P(front, recall) |
|---|---|---|---|:-:|---:|:-:|---:|
| No memory | 0.0 [0.0, 0.0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | yes | 1.000 | yes | 1.000 |
| BA-HAM (hybrid) | 149.9 [129.9, 171.1] | 0.9630 [0.9472, 0.9769] | 0.9806 [0.9722, 0.9880] | yes | 1.000 | yes | 1.000 |
| BA-HAM -plan cache | 149.9 [129.9, 171.1] | 0.9630 [0.9472, 0.9769] | 0.9806 [0.9722, 0.9880] | yes | 1.000 | yes | 1.000 |
| BA-HAM | 149.9 [129.9, 171.1] | 0.9630 [0.9472, 0.9769] | 0.9806 [0.9722, 0.9880] | yes | 1.000 | yes | 1.000 |
| BA-HAM -archive | 150.9 [130.5, 172.4] | 0.9630 [0.9472, 0.9769] | 0.9806 [0.9722, 0.9880] |  | 0.000 |  | 0.000 |
| BA-HAM -semantic | 422.6 [345.6, 507.2] | 0.7843 [0.7491, 0.8185] | 0.8363 [0.8080, 0.8649] |  | 0.000 |  | 0.000 |
| Budgeted Retrieval | 569.9 [497.9, 644.3] | 0.9815 [0.9704, 0.9926] | 0.9889 [0.9822, 0.9956] | yes | 0.972 | yes | 0.946 |
| Hybrid RAG | 583.5 [508.3, 659.1] | 0.9731 [0.9611, 0.9843] | 0.9806 [0.9719, 0.9885] |  | 0.000 |  | 0.000 |
| Summary-only | 701.6 [600.0, 805.8] | 0.9917 [0.9861, 0.9963] | 0.9933 [0.9889, 0.9970] | yes | 1.000 | yes | 0.999 |
| BA-HAM -controller | 860.1 [737.0, 984.7] | 0.9935 [0.9889, 0.9981] | 0.9968 [0.9944, 0.9991] | yes | 0.644 | yes | 0.911 |
| Full context | 952.8 [814.6, 1095.5] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes | 1.000 | yes | 1.000 |

## Paired contrasts: BA-HAM (hybrid) minus comparator

Negative token deltas mean the headline is cheaper. An interval that excludes 0 is a difference the bootstrap supports at 95%.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | -802.9 [-926.0, -683.2] | -0.0370 [-0.0528, -0.0231] | -0.0194 [-0.0278, -0.0120] |
| Summary-only | -551.7 [-640.3, -466.5] | -0.0287 [-0.0463, -0.0139] | -0.0128 [-0.0225, -0.0043] |
| Budgeted Retrieval | -420.1 [-477.8, -363.2] | -0.0185 [-0.0380, 0.0000] | -0.0083 [-0.0194, 0.0020] |
| Hybrid RAG | -433.6 [-494.3, -375.2] | -0.0102 [-0.0315, 0.0093] | 0.0000 [-0.0123, 0.0117] |
| BA-HAM -controller | -710.2 [-818.1, -603.9] | -0.0306 [-0.0444, -0.0194] | -0.0162 [-0.0236, -0.0097] |
| BA-HAM -semantic | -272.8 [-341.9, -210.8] | 0.1787 [0.1389, 0.2185] | 0.1443 [0.1143, 0.1750] |

## How to read this

- An architecture on the front is not beaten on both cost and quality by any other.
- P(front) near 1 means that status is robust to resampling; near 0.5 means it is fragile.
- Several BA-HAM variants can coincide (identical points); ties are all non-dominated.
- No memory sits on the front only as the degenerate zero-cost, zero-quality corner.
- This is the deterministic store simulator: intervals reflect task-instance variation, not model sampling noise.
