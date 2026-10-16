#!/usr/bin/env bash
# Pre-registered T1-T18 v2 run (docs/PREREGISTRATION_T1_T18_V2.md):
# BA-HAM vs paper-faithful baselines, strict comparison, OpenRouter llama-3.3-70b.
#
#   scripts/run_preregistered_t1_t18_v2.sh confirmatory
#
# Each architecture (and the BA-HAM window ablation) runs as its own process in
# its own shard directory; the shards share nothing but the read-only task file
# and the frozen controller checkpoint. The primary shards are merged into one
# summary.json for the analysis. Safe to re-run: every shard resumes, retrying
# only errored or missing cells. The OpenRouter key is taken from the
# environment (or the commented line in .env) and never written or printed.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-confirmatory}"
ROOT="outputs/prereg_t1_t18_v2/${STAGE}"
TASKS="data/tasks/long_horizon_forex_v2.jsonl"
PREREG="docs/PREREGISTRATION_T1_T18_V2.md"
ARCHS=(baham budgeted_retrieval hiagent_paper apc_paper)
PY=.venv/bin/python
mkdir -p "$ROOT/logs"
if [[ -n "$(git status --porcelain -- src tests data/tasks "$PREREG" scripts/run_preregistered_t1_t18_v2.sh)" ]]; then
  echo "Refusing: uncommitted changes in src/, tests/, data/tasks/, the pre-registration or this script." >&2
  exit 1
fi
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  OPENROUTER_API_KEY="$(sed -n 's/^# *OPENROUTER_API_KEY=//p' .env | head -1 | tr -d "\"'" | xargs)"
  export OPENROUTER_API_KEY
fi
[[ -n "$OPENROUTER_API_KEY" ]] || { echo "No OpenRouter key found." >&2; exit 1; }
# Registered condition (process env takes precedence over .env).
export AGENT_MODEL="meta-llama/llama-3.3-70b-instruct"
export OPENROUTER_PROVIDER="deepinfra"
export AGENT_MAX_TOKENS=2048
export AGENT_TEMPERATURE=0.7
export BAHAM_STRICT_COMPARISON=true
export BAHAM_ENFORCE_HORIZON=true
export BAHAM_RULE_GATE=false
export BAHAM_HARNESS_STEERING=false
export BAHAM_APC_SMALL_MODEL="meta-llama/llama-3.1-8b-instruct"
export MT5_MOCK=true
SEEDS="0,1,2"
export BAHAM_SEEDS="$SEEDS"
# BA-HAM's learned controller: frozen into the run directory and pinned.
CKPT="$ROOT/baham_policy.json"
[[ -f "$CKPT" ]] || cp outputs/rl/baham_policy.json "$CKPT"
export BAHAM_RL_CHECKPOINT="$CKPT"
CARD="$ROOT/protocol_card.json"
if [[ ! -f "$CARD" ]]; then
  PYTHONPATH=src $PY - "$CARD" "$TASKS" "$PREREG" "$CKPT" <<'PY'
import datetime, hashlib, json, os, subprocess, sys
card_path, tasks, prereg, ckpt = sys.argv[1:5]
from baham.config import agent_model, agent_temperature, llm_provider_name, strict_comparison
from baham.llm import request_options
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
card = {
    "stage": "confirmatory_v2",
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
    "broker": "mock" if os.environ.get("MT5_MOCK") == "true" else "live",
    "architectures": ["baham", "budgeted_retrieval", "hiagent_paper", "apc_paper"],
    "secondary_arm": "baham with BAHAM_CONTEXT_WINDOW=false",
    "seeds": [0, 1, 2],
    "execution": "one process per architecture shard, merged before analysis",
}
json.dump(card, open(card_path, "w"), indent=2)
print(f"froze protocol card -> {card_path}")
PY
else
  PYTHONPATH=src $PY - "$CARD" "$TASKS" "$CKPT" <<'PY'
import hashlib, json, sys
card = json.load(open(sys.argv[1]))
from baham.config import agent_model
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
problems = []
if card["model"] != agent_model():
    problems.append(f"model changed: card={card['model']!r} now={agent_model()!r}")
if card["tasks_sha256"] != sha(sys.argv[2]):
    problems.append("task file changed")
if card["rl_checkpoint_sha256"] != sha(sys.argv[3]):
    problems.append("controller checkpoint changed")
if problems:
    sys.exit("Refusing to resume: " + "; ".join(problems))
print("protocol card matches; resuming")
PY
fi

run_shard() {  # name out context_window arch
  BAHAM_CONTEXT_WINDOW="$3" PYTHONPATH=src $PY -m baham.cli forex-eval \
    --tasks "$TASKS" --out "$2" --budget-regime balanced --seeds "$SEEDS" \
    --enforce-horizon --resume --architecture "$4" >> "$ROOT/logs/$1.log" 2>&1
}
echo "=== $(date -u +%FT%TZ) launching shards ==="
PIDS=()
for a in "${ARCHS[@]}"; do
  run_shard "$a" "$ROOT/primary/shards/$a" true "$a" & PIDS+=($!)
done
run_shard ablation_no_window "$ROOT/ablation_no_window" false baham & PIDS+=($!)
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
echo "=== $(date -u +%FT%TZ) shards finished (rc=$RC) ==="

PYTHONPATH=src $PY - "$ROOT" "${ARCHS[@]}" <<'PY'
import json, sys
from pathlib import Path
root, archs = Path(sys.argv[1]), sys.argv[2:]
rows = []
for a in archs:
    shard = json.loads((root / "primary/shards" / a / "summary.json").read_text())
    errs = sum(1 for r in shard if r.get("error"))
    print(f"{a}: {len(shard)} rows, {errs} errors")
    rows += shard
keys = [(r["architecture"], r["task_id"], r["seed"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate cells across shards"
(root / "primary/summary.json").write_text(json.dumps(rows, indent=2))
print(f"merged {len(rows)} rows -> {root / 'primary/summary.json'}")
PY
PYTHONPATH=src $PY -m baham.cli prereg-analysis --arm primary="$ROOT/primary" --out "$ROOT/analysis"
PYTHONPATH=src $PY - "$ROOT" <<'PY'
import sys
from pathlib import Path
from baham.prereg_v2_secondary import analyze_secondary, write_report
root = Path(sys.argv[1])
write_report(analyze_secondary(root / "primary", root / "ablation_no_window"), root / "analysis")
print(f"secondary analyses -> {root / 'analysis/secondary.md'}")
PY
echo "=== $(date -u +%FT%TZ) done ==="
exit $RC
