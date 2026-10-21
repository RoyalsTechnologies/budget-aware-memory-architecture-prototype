#!/usr/bin/env bash
# Pre-registered T1-T18 v3 run (docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md):
# baseline fidelity (legacy vs paper-faithful) and BA-HAM's window-only control,
# all on the registered v2 settings, one factor changed per contrast.
#
#   scripts/run_preregistered_t1_t18_v3.sh window     # stage 1: A0 + window-only
#   scripts/run_preregistered_t1_t18_v3.sh fidelity   # stage 2: A0 + F1-F3 + L1-L3
#
# Each stage reruns BA-HAM (A0) so every contrast is concurrent. One process per
# arm, each writing its own shard; the shards are merged (the window-only arm
# relabelled) before the analysis. Safe to re-run: every shard resumes,
# retrying only errored or missing cells.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:?usage: run_preregistered_t1_t18_v3.sh window|fidelity}"
ROOT="outputs/prereg_t1_t18_v3/${STAGE}"
TASKS="data/tasks/long_horizon_forex_v2.jsonl"
PREREG="docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md"
V2="outputs/prereg_t1_t18_v2/confirmatory"
PY=.venv/bin/python
case "$STAGE" in
  window) ARMS=(baham); WINDOW_ARM=1 ;;
  fidelity) ARMS=(baham budgeted_retrieval hiagent_paper apc_paper fixed_rag hiagent agentic_plan_caching); WINDOW_ARM=0 ;;
  *) echo "Stage must be window or fidelity." >&2; exit 1 ;;
esac
mkdir -p "$ROOT/logs"
if [[ -n "$(git status --porcelain -- src tests data/tasks "$PREREG" scripts/run_preregistered_t1_t18_v3.sh)" ]]; then
  echo "Refusing: uncommitted changes in src/, tests/, data/tasks/, the pre-registration or this script." >&2
  exit 1
fi
grep -q '^Status: REGISTERED' "$PREREG" || { echo "Refusing: $PREREG is not marked REGISTERED." >&2; exit 1; }
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  OPENROUTER_API_KEY="$(sed -n 's/^# *OPENROUTER_API_KEY=//p' .env | head -1 | tr -d "\"'" | xargs)"
  export OPENROUTER_API_KEY
fi
[[ -n "$OPENROUTER_API_KEY" ]] || { echo "No OpenRouter key found." >&2; exit 1; }
# Registered condition: identical to v2 (process env takes precedence over .env).
export AGENT_MODEL="meta-llama/llama-3.3-70b-instruct"
export OPENROUTER_PROVIDER="deepinfra"
export AGENT_MAX_TOKENS=2048
export AGENT_TEMPERATURE=0.7
export BAHAM_STRICT_COMPARISON=true
export BAHAM_ENFORCE_HORIZON=true
export BAHAM_RULE_GATE=false
export BAHAM_HARNESS_STEERING=false
export BAHAM_APC_SMALL_MODEL="meta-llama/llama-3.1-8b-instruct"
export BAHAM_TASK_CARD=false
export BAHAM_CONTEXT_CONTROLLER=off
export BAHAM_PERTURBATION=clean
export MT5_MOCK=true
export LLM_TIMEOUT=300
SEEDS="0,1,2"
export BAHAM_SEEDS="$SEEDS"
CKPT="$ROOT/baham_policy.json"
[[ -f "$CKPT" ]] || cp "$V2/baham_policy.json" "$CKPT"
export BAHAM_RL_CHECKPOINT="$CKPT"
CARD="$ROOT/protocol_card.json"
export V3_STAGE="$STAGE"
export V3_ARMS="${ARMS[*]}$([[ "$WINDOW_ARM" == 1 ]] && echo " baham_window_only")"
if [[ ! -f "$CARD" ]]; then
  PYTHONPATH=src $PY - "$CARD" "$TASKS" "$PREREG" "$CKPT" <<'PY'
import datetime, hashlib, json, os, subprocess, sys
card_path, tasks, prereg, ckpt = sys.argv[1:5]
from baham.config import agent_model, agent_temperature, llm_provider_name, strict_comparison
from baham.llm import request_options
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({
    "stage": "confirmatory_v3_" + os.environ["V3_STAGE"],
    "frozen_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "tasks_file": tasks, "tasks_sha256": sha(tasks),
    "preregistration_sha256": sha(prereg),
    "rl_checkpoint_sha256": sha(ckpt),
    "model": agent_model(), "provider": llm_provider_name(),
    "request_options": request_options(),
    "apc_small_model": os.environ["BAHAM_APC_SMALL_MODEL"],
    "agent_temperature": agent_temperature(),
    "strict_comparison": strict_comparison(),
    "arms": os.environ["V3_ARMS"].split(),
    "seeds": [0, 1, 2],
}, open(card_path, "w"), indent=2)
print(f"froze protocol card -> {card_path}")
PY
else
  PYTHONPATH=src $PY - "$CARD" "$TASKS" "$CKPT" <<'PY'
import hashlib, json, sys
card = json.load(open(sys.argv[1]))
from baham.config import agent_model
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
problems = [m for m, ok in (
    ("model changed", card["model"] == agent_model()),
    ("task file changed", card["tasks_sha256"] == sha(sys.argv[2])),
    ("controller checkpoint changed", card["rl_checkpoint_sha256"] == sha(sys.argv[3])),
) if not ok]
if problems:
    sys.exit("Refusing to resume: " + "; ".join(problems))
print("protocol card matches; resuming")
PY
fi

run_shard() {  # name out memory_pack arch
  BAHAM_MEMORY_PACK="$3" PYTHONPATH=src $PY -m baham.cli forex-eval \
    --tasks "$TASKS" --out "$2" --budget-regime balanced --seeds "$SEEDS" \
    --enforce-horizon --resume --architecture "$4" >> "$ROOT/logs/$1.log" 2>&1
}
echo "=== $(date -u +%FT%TZ) launching shards ==="
PIDS=()
for a in "${ARMS[@]}"; do
  run_shard "$a" "$ROOT/shards/$a" true "$a" & PIDS+=($!)
done
if [[ "$WINDOW_ARM" == 1 ]]; then
  run_shard baham_window_only "$ROOT/shards/baham_window_only" false baham & PIDS+=($!)
fi
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
echo "=== $(date -u +%FT%TZ) shards finished (rc=$RC) ==="

EXTRA=""; [[ "$WINDOW_ARM" == 1 ]] && EXTRA="baham_window_only"
PYTHONPATH=src $PY - "$ROOT" "$V2" "$STAGE" "${ARMS[@]}" $EXTRA <<'PY'
import json, sys
from pathlib import Path
from baham.prereg_v3_fidelity import analyze, write_report
root, v2, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rows = []
for a in sys.argv[4:]:
    shard = json.loads((root / "shards" / a / "summary.json").read_text())
    if a == "baham_window_only":
        shard = [{**r, "architecture": "baham_window_only"} for r in shard]
    print(f"{a}: {len(shard)} rows, {sum(1 for r in shard if r.get('error'))} errors")
    rows += shard
keys = [(r["architecture"], r["task_id"], r["seed"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate cells across shards"
(root / "summary.json").write_text(json.dumps(rows, indent=2))
v2_rows = []
for shard in (v2 / "primary" / "shards").glob("*/summary.json"):
    v2_rows += json.loads(shard.read_text())
write_report(analyze(rows, v2_rows=v2_rows, stage=stage), root / "analysis")
print(f"analysis -> {root / 'analysis/v3_fidelity.md'}")
PY
echo "=== $(date -u +%FT%TZ) done ==="
exit $RC
