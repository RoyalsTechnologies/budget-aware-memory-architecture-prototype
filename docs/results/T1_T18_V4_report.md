# Pre-registered T1_T18 analysis

Arms: primary. Instances (task, seed): 54 total, 47 used, 7 excluded (listwise: any error or missing cell). Paired cluster bootstrap, 2000 replicates, seed 0. Non-inferiority margin 0.10; confirmatory intervals Bonferroni-adjusted to 99.17%.

## Per-architecture means (95% intervals)

| Arm | Architecture | Success | Delayed recall | Tokens | Tokens/step | Errors |
|---|---|---|---|---|---|---:|
| primary | BA-HAM | +0.766 [+0.638, +0.872] | +1.000 [+1.000, +1.000] | +64980 [+63772, +66617] | +1605 [+1591, +1620] | 0 |
| primary | Budgeted Retrieval | +0.277 [+0.149, +0.404] | +0.596 [+0.468, +0.723] | +68082 [+66717, +69809] | +1639 [+1627, +1652] | 0 |
| primary | HiAgent | +0.553 [+0.404, +0.702] | +0.809 [+0.734, +0.872] | +108259 [+105724, +111535] | +2674 [+2638, +2715] | 3 |
| primary | APC | +0.830 [+0.723, +0.936] | +0.947 [+0.883, +1.000] | +346072 [+320151, +376184] | +8531 [+7941, +9234] | 5 |

## Confirmatory contrasts: BA-HAM minus baseline

| Arm | Baseline | Δ tokens (adj) | Δ success (adj) | H1 cheaper | H2 non-inferior |
|---|---|---|---|:-:|:-:|
| primary | Budgeted Retrieval | -3103 [-4260, -2107] | +0.489 [+0.319, +0.681] | yes | yes |
| primary | HiAgent | -43280 [-45930, -41198] | +0.213 [+0.007, +0.426] | yes | yes |
| primary | APC | -281092 [-323107, -249019] | -0.064 [-0.277, +0.128] | yes | no |

## Verdict rules (fixed in advance)

- H1 holds for a baseline when the adjusted Δ-tokens interval lies entirely below 0.
- H2 holds when the adjusted Δ-success lower bound exceeds −0.10.
- The headline claim (cheaper at non-inferior quality) is supported only for baselines where both H1 and H2 hold in every arm.
- H3 fails (rankings depend on harness steering) if any contrast flips sign across arms with both intervals excluding 0.
