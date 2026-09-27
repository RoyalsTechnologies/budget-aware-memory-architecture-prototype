#!/usr/bin/env bash
# RQ2: matched knockouts on the delayed-recall store protocol.
# Intact baham_utility versus baham_no_controller, baham_no_semantic,
# baham_no_plan_cache, and baham_no_archive. Same tasks as RQ3 held-out
# (seeds 10000..) so the utility row is a replication, not a new family.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT="${OUT:-outputs/ablation/rq2_knockout}"
HORIZONS="${HORIZONS:-8,16,32}"
N_TASKS="${N_TASKS:-12}"

python3 -m baham.cli ablation-eval \
  --horizons "$HORIZONS" \
  --n-tasks "$N_TASKS" \
  --seed 0 \
  --held-out-offset 10000 \
  --out "$OUT"
