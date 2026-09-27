#!/usr/bin/env bash
# Seeded live forex comparison: two tasks, five architectures, two repeat runs.
# Writes outputs/forex_eval_defense/manifest.json with model, temperature,
# tokenizer, prompt hash, and seeds. Requires a working LLM (.env) and
# MetaTrader 5 (docker compose siliconmt5).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
# Local llama3 often exceeds the default 600s on the first forex step.
export LLM_TIMEOUT="${LLM_TIMEOUT:-1800}"
python3 -m baham.cli forex-eval \
  --tasks data/tasks/defense_forex.jsonl \
  --architecture baham \
  --architecture baham_utility \
  --architecture fixed_rag \
  --architecture hiagent \
  --architecture agentic_plan_caching \
  --budget-regime balanced \
  --seeds 0,1 \
  --out outputs/forex_eval_defense
