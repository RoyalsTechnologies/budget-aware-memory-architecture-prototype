# T1–T18 v3: baseline fidelity and window-only control

Instances: 54 total, 54 used. Paired cluster bootstrap, 2000 replicates, seed 0; confirmatory intervals at 99.375% (8 tests).

## Means (95% intervals)

| Arm | Success | Delayed recall | Tokens |
|---|---|---|---|
| BA-HAM | +0.481 [+0.352, +0.611] | +1.000 [+1.000, +1.000] | +64072 [+62973, +65436] |
| BA-HAM window-only | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +65778 [+64742, +67010] |

## Window-only control (W1, W2)

- W1 Δ delayed recall (BA-HAM − window-only): +1.000 [+1.000, +1.000] → holds
- W2 Δ success (BA-HAM − window-only): +0.481 [+0.296, +0.648] → holds
- Δ tokens (BA-HAM − window-only, 95%): -1707 [-2376, -1040]

## Drift check (v3 − v2, 95%)

- BA-HAM: success -0.074 [-0.185, +0.037], tokens -189 [-592, +213]
