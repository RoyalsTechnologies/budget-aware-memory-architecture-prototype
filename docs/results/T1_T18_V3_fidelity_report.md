# T1–T18 v3: baseline fidelity and window-only control

Instances: 54 total, 54 used. Paired cluster bootstrap, 2000 replicates, seed 0; confirmatory intervals at 99.375% (8 tests).

## Means (95% intervals)

| Arm | Success | Delayed recall | Tokens |
|---|---|---|---|
| BA-HAM | +0.407 [+0.278, +0.537] | +1.000 [+1.000, +1.000] | +64169 [+62963, +65764] |
| Budgeted Retrieval (faithful) | +0.481 [+0.352, +0.611] | +0.704 [+0.593, +0.815] | +67975 [+66403, +69892] |
| Budgeted Retrieval (legacy) | +0.759 [+0.648, +0.870] | +1.000 [+1.000, +1.000] | +362609 [+341814, +382684] |
| HiAgent (faithful) | +0.426 [+0.296, +0.556] | +0.981 [+0.944, +1.000] | +104729 [+99814, +110511] |
| HiAgent (legacy) | +0.519 [+0.389, +0.648] | +1.000 [+1.000, +1.000] | +342638 [+326464, +358954] |
| APC (faithful) | +0.426 [+0.296, +0.556] | +0.833 [+0.731, +0.917] | +413869 [+392903, +434961] |
| APC (legacy) | +0.389 [+0.259, +0.519] | +1.000 [+1.000, +1.000] | +273879 [+256463, +291381] |

## Fidelity contrasts (D1 cost, D2 success)

| Baseline | Saving vs legacy | Saving vs faithful | D1 difference | D1 | Δ success vs legacy | Δ success vs faithful | D2 difference | D2 |
|---|---|---|---|---|---|---|---|---|
| Budgeted Retrieval | 82.3% [81.0%, 83.5%] | 5.6% [4.1%, 7.4%] | 76.7% [74.5%, 78.7%] | yes | -0.352 [-0.537, -0.204] | -0.074 [-0.278, +0.125] | -0.278 [-0.444, -0.130] | yes |
| HiAgent | 81.3% [80.2%, 82.4%] | 38.7% [35.1%, 43.3%] | 42.5% [38.1%, 46.1%] | yes | -0.111 [-0.310, +0.056] | -0.019 [-0.222, +0.185] | -0.093 [-0.315, +0.111] | no |
| APC | 76.6% [74.4%, 78.2%] | 84.5% [83.5%, 85.3%] | -7.9% [-10.2%, -5.7%] | yes | +0.019 [-0.130, +0.167] | -0.019 [-0.273, +0.222] | +0.037 [-0.236, +0.292] | no |

Secondary: v2 verdicts recomputed (H1 cheaper / H2 non-inferior):

| Baseline | vs legacy | vs faithful |
|---|---|---|
| Budgeted Retrieval | H1 yes, H2 no | H1 yes, H2 no |
| HiAgent | H1 yes, H2 no | H1 yes, H2 no |
| APC | H1 yes, H2 no | H1 yes, H2 no |

## Drift check (v3 − v2, 95%)

- BA-HAM: success -0.148 [-0.278, -0.019], tokens -91 [-479, +319]
- Budgeted Retrieval (faithful): success -0.074 [-0.204, +0.056], tokens +353 [-442, +1161]
- HiAgent (faithful): success +0.019 [-0.130, +0.167], tokens +3759 [-833, +9325]
- APC (faithful): success +0.056 [-0.093, +0.204], tokens -11351 [-34377, +10395]
