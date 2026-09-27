#!/usr/bin/env bash
# Live forex RQ3: baham (learned policy) vs baham_utility (teacher).
# Same defense tasks and balanced budget; two repeat-run ids.
# Requires .env LLM credentials and a working MetaTrader 5 bridge.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export LLM_TIMEOUT="${LLM_TIMEOUT:-1800}"
# qwen2:1.5b loops on account_summary and never completes the forex tool protocol.
# Pin llama3 unless the caller overrides. Cloud keys in .env can steal the
# request; pass OPENAI_BASE_URL=http://localhost:11434/v1 if that happens.
MODEL="${AGENT_MODEL:-llama3:latest}"
python3 -m baham.cli forex-eval \
  --tasks data/tasks/defense_forex.jsonl \
  --architecture baham \
  --architecture baham_utility \
  --budget-regime balanced \
  --seeds 0,1 \
  --model "$MODEL" \
  --out outputs/forex_eval_rq3_live
