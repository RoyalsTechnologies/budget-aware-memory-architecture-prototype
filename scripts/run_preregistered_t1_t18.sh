#!/usr/bin/env bash
# Pre-registered live T1_T18 run (see docs/PREREGISTRATION_T1_T18.md).
#
#   scripts/run_preregistered_t1_t18.sh pilot          # 2 tasks x seed 0, both arms
#   scripts/run_preregistered_t1_t18.sh confirmatory   # full design, clean tree only
#
# Safe to re-run: each arm resumes, retrying only errored or missing cells.
set -euo pipefail

STAGE="${1:-pilot}"
cd "$(dirname "$0")/.."
ROOT="outputs/prereg_t1_t18/${STAGE}"
TASKS="data/tasks/long_horizon_forex.jsonl"
mkdir -p "$ROOT"

if [[ "$STAGE" == "confirmatory" ]]; then
  if [[ -n "$(git status --porcelain -- src tests data/tasks docs/PREREGISTRATION_T1_T18.md)" ]]; then
    echo "Refusing confirmatory run: uncommitted changes in src/, tests/, data/tasks/ or the pre-registration." >&2
    echo "Commit (and log any deviation in docs/PREREGISTRATION_T1_T18.md) first." >&2
    exit 1
  fi
  SEEDS="0,1,2"
  LIMIT_ARGS=()
elif [[ "$STAGE" == "pilot" ]]; then
  SEEDS="0"
  LIMIT_ARGS=(--limit 2)
else
  echo "usage: $0 pilot|confirmatory" >&2
  exit 2
fi

# Registered condition. Process env takes precedence over .env (load_dotenv
# only fills unset keys), so these values are what actually runs.
export AGENT_TEMPERATURE=0.7
export BAHAM_SEEDS="$SEEDS"
export BAHAM_ENFORCE_HORIZON=true
export BAHAM_RULE_GATE=false

# Freeze the protocol card once; later resumes must match it.
CARD="$ROOT/protocol_card.json"
if [[ ! -f "$CARD" ]]; then
  PYTHONPATH=src python3 - "$CARD" "$STAGE" "$TASKS" <<'PY'
import hashlib, json, subprocess, sys, datetime
card_path, stage, tasks = sys.argv[1:4]
from baham.config import agent_model, agent_temperature, enforce_horizon, rule_gate, llm_provider_name
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
card = {
    "stage": stage,
    "frozen_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
    "tasks_file": tasks,
    "tasks_sha256": sha(tasks),
    "preregistration_sha256": sha("docs/PREREGISTRATION_T1_T18.md"),
    "model": agent_model(),
    "provider": llm_provider_name(),
    "agent_temperature": agent_temperature(),
    "enforce_horizon": enforce_horizon(),
    "rule_gate": rule_gate(),
    "arms": {"steering_on": True, "steering_off": False},
}
json.dump(card, open(card_path, "w"), indent=2)
print(f"froze protocol card -> {card_path}")
PY
else
  # Refuse to resume under a different model or task file than the card.
  PYTHONPATH=src python3 - "$CARD" "$TASKS" <<'PY'
import hashlib, json, sys
card = json.load(open(sys.argv[1]))
from baham.config import agent_model
problems = []
if card["model"] != agent_model():
    problems.append(f"model changed: card={card['model']!r} now={agent_model()!r}")
if card["tasks_sha256"] != hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest():
    problems.append("task file changed since the protocol card was frozen")
if problems:
    sys.exit("Refusing to resume: " + "; ".join(problems))
print("protocol card matches; resuming")
PY
fi

for ARM in steering_on steering_off; do
  if [[ "$ARM" == "steering_on" ]]; then STEER=true; else STEER=false; fi
  echo "=== arm: $ARM (BAHAM_HARNESS_STEERING=$STEER) ==="
  BAHAM_HARNESS_STEERING="$STEER" PYTHONPATH=src python3 -m baham.cli forex-eval \
    --tasks "$TASKS" \
    --out "$ROOT/$ARM" \
    --budget-regime balanced \
    --seeds "$SEEDS" \
    --enforce-horizon \
    --resume \
    ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
done

PYTHONPATH=src python3 -m baham.cli prereg-analysis \
  --arm "steering_on=$ROOT/steering_on" \
  --arm "steering_off=$ROOT/steering_off" \
  --out "$ROOT/analysis"

if [[ "$STAGE" == "pilot" ]]; then
  echo
  echo "PILOT ONLY - not confirmatory. Check seconds/call in $ROOT/*/summary.json (latency_ms)"
  echo "before launching: scripts/run_preregistered_t1_t18.sh confirmatory"
fi
