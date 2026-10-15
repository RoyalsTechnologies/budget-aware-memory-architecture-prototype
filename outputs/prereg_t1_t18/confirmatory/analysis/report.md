# Pre-registered T1_T18 analysis

Arms: steering_on, steering_off. Instances (task, seed): 54 total, 54 used, 0 excluded (listwise: any error or missing cell). Paired cluster bootstrap, 2000 replicates, seed 0. Non-inferiority margin 0.10; confirmatory intervals Bonferroni-adjusted to 99.17%.

## Per-architecture means (95% intervals)

| Arm | Architecture | Success | Delayed recall | Tokens | Tokens/step | Errors |
|---|---|---|---|---|---|---:|
| steering_on | BA-HAM | +0.019 [+0.000, +0.056] | +1.000 [+1.000, +1.000] | +60079 [+59139, +61367] | +1481 [+1473, +1490] | 0 |
| steering_on | Budgeted Retrieval | +0.222 [+0.111, +0.333] | +1.000 [+1.000, +1.000] | +275253 [+265050, +287839] | +6753 [+6591, +6935] | 0 |
| steering_on | HiAgent | +0.093 [+0.019, +0.185] | +1.000 [+1.000, +1.000] | +293234 [+279972, +310599] | +7161 [+6961, +7424] | 0 |
| steering_on | APC | +0.167 [+0.074, +0.278] | +1.000 [+1.000, +1.000] | +180481 [+168982, +195773] | +4438 [+4180, +4815] | 0 |
| steering_off | BA-HAM | +0.056 [+0.000, +0.130] | +1.000 [+1.000, +1.000] | +60765 [+59842, +62006] | +1498 [+1493, +1503] | 0 |
| steering_off | Budgeted Retrieval | +0.093 [+0.019, +0.167] | +0.981 [+0.944, +1.000] | +329899 [+316729, +344539] | +8118 [+7847, +8402] | 0 |
| steering_off | HiAgent | +0.130 [+0.056, +0.222] | +1.000 [+1.000, +1.000] | +331057 [+317611, +346412] | +8132 [+7875, +8414] | 0 |
| steering_off | APC | +0.074 [+0.019, +0.148] | +0.981 [+0.944, +1.000] | +226115 [+212058, +241955] | +5577 [+5232, +5985] | 0 |

## Confirmatory contrasts: BA-HAM minus baseline

| Arm | Baseline | Δ tokens (adj) | Δ success (adj) | H1 cheaper | H2 non-inferior |
|---|---|---|---|:-:|:-:|
| steering_on | Budgeted Retrieval | -215174 [-232445, -203602] | -0.204 [-0.370, -0.056] | yes | no |
| steering_on | HiAgent | -233155 [-256588, -217148] | -0.074 [-0.204, +0.037] | yes | no |
| steering_on | APC | -120402 [-142544, -106729] | -0.148 [-0.296, -0.019] | yes | no |
| steering_off | Budgeted Retrieval | -269135 [-287780, -253073] | -0.037 [-0.179, +0.105] | yes | no |
| steering_off | HiAgent | -270292 [-290005, -253400] | -0.074 [-0.204, +0.037] | yes | no |
| steering_off | APC | -165350 [-190049, -148033] | -0.019 [-0.148, +0.111] | yes | no |

## H3 steering robustness (difference-in-differences, arm1 − arm2)

| Baseline | DiD Δ tokens | DiD Δ success | Sign flip (tokens) | Sign flip (success) |
|---|---|---|:-:|:-:|
| Budgeted Retrieval | +53961 [+42164, +66079] | -0.167 [-0.315, -0.019] | no | no |
| HiAgent | +37137 [+25613, +49111] | +0.000 [-0.130, +0.148] | no | no |
| APC | +44948 [+22479, +66210] | -0.130 [-0.278, +0.000] | no | no |

## Verdict rules (fixed in advance)

- H1 holds for a baseline when the adjusted Δ-tokens interval lies entirely below 0.
- H2 holds when the adjusted Δ-success lower bound exceeds −0.10.
- The headline claim (cheaper at non-inferior quality) is supported only for baselines where both H1 and H2 hold in every arm.
- H3 fails (rankings depend on harness steering) if any contrast flips sign across arms with both intervals excluding 0.
