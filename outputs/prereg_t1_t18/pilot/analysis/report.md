# Pre-registered T1_T18 analysis

Arms: steering_on, steering_off. Instances (task, seed): 2 total, 2 used, 0 excluded (listwise: any error or missing cell). Paired cluster bootstrap, 2000 replicates, seed 0. Non-inferiority margin 0.10; confirmatory intervals Bonferroni-adjusted to 99.17%.

## Per-architecture means (95% intervals)

| Arm | Architecture | Success | Delayed recall | Tokens | Tokens/step | Errors |
|---|---|---|---|---|---|---:|
| steering_on | BA-HAM | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +59663 [+59059, +60267] | +1492 [+1476, +1507] | 0 |
| steering_on | Budgeted Retrieval | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +269346 [+257064, +281628] | +6734 [+6427, +7041] | 0 |
| steering_on | HiAgent | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +287601 [+276080, +299122] | +7190 [+6902, +7478] | 0 |
| steering_on | APC | +0.500 [+0.000, +1.000] | +1.000 [+1.000, +1.000] | +165611 [+160251, +170971] | +4140 [+4006, +4274] | 0 |
| steering_off | BA-HAM | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +60577 [+60289, +60865] | +1514 [+1507, +1522] | 0 |
| steering_off | Budgeted Retrieval | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +302754 [+279032, +326477] | +7569 [+6976, +8162] | 0 |
| steering_off | HiAgent | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +322168 [+321368, +322969] | +8054 [+8034, +8074] | 0 |
| steering_off | APC | +0.000 [+0.000, +0.000] | +1.000 [+1.000, +1.000] | +246157 [+230228, +262086] | +6154 [+5756, +6552] | 0 |

## Confirmatory contrasts: BA-HAM minus baseline

| Arm | Baseline | Δ tokens (adj) | Δ success (adj) | H1 cheaper | H2 non-inferior |
|---|---|---|---|:-:|:-:|
| steering_on | Budgeted Retrieval | -209683 [-221361, -198005] | +0.000 [+0.000, +0.000] | yes | yes |
| steering_on | HiAgent | -227938 [-238855, -217021] | +0.000 [+0.000, +0.000] | yes | yes |
| steering_on | APC | -105948 [-110704, -101192] | -0.500 [-1.000, +0.000] | yes | no |
| steering_off | Budgeted Retrieval | -242178 [-265612, -218743] | +0.000 [+0.000, +0.000] | yes | yes |
| steering_off | HiAgent | -261592 [-262680, -260503] | +0.000 [+0.000, +0.000] | yes | yes |
| steering_off | APC | -185580 [-201797, -169363] | +0.000 [+0.000, +0.000] | yes | yes |

## H3 steering robustness (difference-in-differences, arm1 − arm2)

| Baseline | DiD Δ tokens | DiD Δ success | Sign flip (tokens) | Sign flip (success) |
|---|---|---|:-:|:-:|
| Budgeted Retrieval | +32494 [+20738, +44251] | +0.000 [+0.000, +0.000] | no | no |
| HiAgent | +33654 [+21648, +45659] | +0.000 [+0.000, +0.000] | no | no |
| APC | +79632 [+58659, +100605] | -0.500 [-1.000, +0.000] | no | no |

## Verdict rules (fixed in advance)

- H1 holds for a baseline when the adjusted Δ-tokens interval lies entirely below 0.
- H2 holds when the adjusted Δ-success lower bound exceeds −0.10.
- The headline claim (cheaper at non-inferior quality) is supported only for baselines where both H1 and H2 hold in every arm.
- H3 fails (rankings depend on harness steering) if any contrast flips sign across arms with both intervals excluding 0.
