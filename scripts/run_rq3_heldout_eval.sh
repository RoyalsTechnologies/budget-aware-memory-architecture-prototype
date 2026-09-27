#!/usr/bin/env bash
# RQ3: held-out baham vs baham_utility on the delayed-recall store protocol.
# Train on seeds 0..N-1, evaluate on seeds 10000..10000+N-1.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
POLICY="${POLICY:-outputs/rl/baham_policy.json}"
OUT="${OUT:-outputs/rl/rq3_heldout}"
HORIZONS="${HORIZONS:-8,16,32}"
N_TASKS="${N_TASKS:-12}"

python3 -m baham.cli train-rl \
  --horizons "$HORIZONS" \
  --n-tasks "$N_TASKS" \
  --imitate-epochs 15 \
  --rl-epochs 10 \
  --episodes-per-epoch 8 \
  --seed 0 \
  --trajectories outputs/rl/no_logged_trajectories \
  --out "$POLICY"

python3 -m baham.cli eval-rl \
  --checkpoint "$POLICY" \
  --horizons "$HORIZONS" \
  --n-tasks "$N_TASKS" \
  --seed 0 \
  --held-out-offset 10000 \
  --out "$OUT"
