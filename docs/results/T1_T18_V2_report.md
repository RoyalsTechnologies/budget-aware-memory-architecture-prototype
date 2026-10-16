# Pre-registered T1_T18 analysis

Arms: primary. Instances (task, seed): 54 total, 54 used, 0 excluded (listwise: any error or missing cell). Paired cluster bootstrap, 2000 replicates, seed 0. Non-inferiority margin 0.10; confirmatory intervals Bonferroni-adjusted to 99.17%.

## Per-architecture means (95% intervals)

| Arm | Architecture | Success | Delayed recall | Tokens | Tokens/step | Errors |
|---|---|---|---|---|---|---:|
| primary | BA-HAM | +0.556 [+0.426, +0.685] | +1.000 [+1.000, +1.000] | +64261 [+63157, +65650] | +1583 [+1571, +1596] | 0 |
| primary | Budgeted Retrieval | +0.556 [+0.426, +0.685] | +0.796 [+0.685, +0.907] | +67622 [+66174, +69360] | +1604 [+1595, +1615] | 0 |
| primary | HiAgent | +0.407 [+0.278, +0.537] | +0.981 [+0.944, +1.000] | +100971 [+98363, +103963] | +2465 [+2416, +2524] | 0 |
| primary | APC | +0.370 [+0.241, +0.500] | +0.852 [+0.759, +0.935] | +425220 [+403777, +448928] | +10451 [+10020, +10919] | 0 |

## Confirmatory contrasts: BA-HAM minus baseline

| Arm | Baseline | Δ tokens (adj) | Δ success (adj) | H1 cheaper | H2 non-inferior |
|---|---|---|---|:-:|:-:|
| primary | Budgeted Retrieval | -3361 [-4572, -2269] | +0.000 [-0.204, +0.222] | yes | no |
| primary | HiAgent | -36710 [-40279, -33800] | +0.148 [-0.012, +0.315] | yes | yes |
| primary | APC | -360959 [-391509, -332380] | +0.185 [-0.056, +0.407] | yes | yes |

## Verdict rules (fixed in advance)

- H1 holds for a baseline when the adjusted Δ-tokens interval lies entirely below 0.
- H2 holds when the adjusted Δ-success lower bound exceeds −0.10.
- The headline claim (cheaper at non-inferior quality) is supported only for baselines where both H1 and H2 hold in every arm.
- H3 fails (rankings depend on harness steering) if any contrast flips sign across arms with both intervals excluding 0.
