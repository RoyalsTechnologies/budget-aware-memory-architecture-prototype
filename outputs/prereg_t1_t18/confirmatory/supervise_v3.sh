#!/bin/bash
# Detached supervisor v3 (v2 + bridge outage must persist BRIDGE_FAIL_MIN consecutive checks) for the confirmatory run (prereg D11, D12).
# Recovers MT5 authorisation drops and Docker/bridge outages automatically;
# raises a macOS notification once for anything else that needs a person.
# Start it in its own session:  perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash supervise_detached.sh
REPO=/Users/macintosh/development/budget-aware-memory-architectures-prototype
R=$REPO/outputs/prereg_t1_t18/confirmatory
LOG=$R/supervisor.log
STALL_MIN=50
RETRY_MIN=15
MAX_RECOVERIES=30
BRIDGE_FAIL_MIN=4   # a slow MT5 call can fail one health check; act only on a sustained outage
bridge_fails=0
recoveries=0

log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
alert() { log "ALERT: $*"; osascript -e "display notification \"$*\" with title \"BA-HAM confirmatory run\"" >/dev/null 2>&1; }

counts() {  # completed  auth_errors  other_errors
  python3 - "$R" <<'PY'
import json, os, sys
r = sys.argv[1]; ok = auth = other = 0
for a in ("steering_on", "steering_off"):
    f = os.path.join(r, a, "summary.json")
    if not os.path.exists(f):
        continue
    for x in json.load(open(f)):
        e = x.get("error") or ""
        if not e: ok += 1
        # MT5 bridge faults (auth drop, terminal IPC timeout) are infrastructure
        elif "authorization failed" in e.lower() or "mt5 bridge initialize failed" in e.lower(): auth += 1
        else: other += 1
print(ok, auth, other)
PY
}

# [r] keeps pgrep from matching this script's own command lines
running() { pgrep -f "[r]un_preregistered_t1_t18" >/dev/null; }
daemon_up() { timeout 15 docker info >/dev/null 2>&1; }
bridge_up() { timeout 20 docker ps --format '{{.Names}} {{.Status}}' 2>/dev/null | grep -q "siliconmt5.*healthy"; }

probe() {
  cd "$REPO" && PYTHONPATH=src MT5_BRIDGE_INIT_ATTEMPTS=3 MT5_BRIDGE_INIT_DELAY_SEC=10 \
    timeout 150 .venv/bin/python3 -c "
from baham.integrations.forex_broker import create_forex_client
with create_forex_client() as c: c.account_summary()
print('ok')" 2>/dev/null | grep -q '^ok$'
}

restart_docker() {
  log "restarting Docker Desktop"
  osascript -e 'quit app "Docker"' >/dev/null 2>&1
  for i in $(seq 1 20); do pgrep -f "[c]om.docker.backend" >/dev/null || break; sleep 3; done
  pkill -KILL -f "Docker Desktop" 2>/dev/null; pkill -KILL -f com.docker.backend 2>/dev/null; sleep 3
  open -a Docker
  for i in $(seq 1 48); do daemon_up && return 0; sleep 5; done
  return 1
}

restore_bridge() {  # 0 when authorisation is verified
  for attempt in 1 2 3; do
    daemon_up || restart_docker
    timeout 120 docker start siliconmt5 >/dev/null 2>&1 || \
      (cd "$REPO" && timeout 180 docker compose up -d metatrader5 >/dev/null 2>&1)
    for i in $(seq 1 18); do bridge_up && break; sleep 10; done
    sleep 45
    if probe; then log "bridge restored and authorisation verified (attempt $attempt)"; return 0; fi
    log "authorisation not verified (attempt $attempt); restarting bridge container"
    timeout 90 docker restart siliconmt5 >/dev/null 2>&1
  done
  return 1
}

launch() {  # the run gets its own session too, so stopping the supervisor never stops it
  cd "$REPO" && echo "=== resume ($1) $(date -u +%FT%TZ) ===" >> "$R/run.log"
  nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash -c \
    "source .venv/bin/activate && exec caffeinate -is bash scripts/run_preregistered_t1_t18.sh confirmatory" \
    >> "$R/run.log" 2>&1 < /dev/null &
  sleep 20
}

stop_run() {
  pkill -TERM -f "[r]un_preregistered_t1_t18"; pkill -TERM -f "[b]aham.cli forex-eval"; sleep 5
  pkill -KILL -f "[b]aham.cli forex-eval" 2>/dev/null
}

recover() {  # $1 reason, $2 deviation tag
  recoveries=$((recoveries + 1))
  log "recovery #$recoveries: $1"
  stop_run
  if restore_bridge; then
    launch "after $1, recovery #$recoveries ($2, not counted)"
    return 0
  fi
  return 1
}

# ---- start ----------------------------------------------------------------
if ! running; then
  label="${START_LABEL:-supervisor v2 start}"
  if bridge_up && probe; then launch "$label"
  elif restore_bridge; then launch "$label; bridge restored first"
  else alert "Cannot restore MT5 bridge at start; log in at http://localhost:6081/vnc.html"; fi
fi
read ok auth other < <(counts)
auth_floor=$auth; other_seen=$other; next_ms=$(( (ok / 43 + 1) * 43 ))
last_ok=$ok; last_change=$(date +%s); stall_alerted=0; dead_alerted=0; retry_at=0
log "supervisor v3 armed: completed=$ok auth_errors=$auth other_errors=$other next_milestone=$next_ms"

while true; do
  sleep 60
  read ok auth other < <(counts)
  now=$(date +%s)
  if [ "$ok" != "$last_ok" ]; then last_ok=$ok; last_change=$now; stall_alerted=0; dead_alerted=0; fi
  [ "$auth" -lt "$auth_floor" ] && auth_floor=$auth

  # a run that exits with error rows writes a report too; only an error-free finish is DONE
  if [ -f "$R/analysis/report.md" ] && ! running && [ "$auth" -eq 0 ] && [ "$other" -eq 0 ]; then
    alert "DONE: confirmatory run finished; $ok completed; $recoveries auto-recoveries"; exit 0
  fi
  if ! running && [ "$auth" -gt 0 ] && [ "$now" -ge "$retry_at" ]; then
    if recover "run exited with MT5 authorisation errors" "D11"; then
      read ok auth other < <(counts); auth_floor=$auth; last_change=$(date +%s)
    else
      alert "MT5 authorisation could not be restored; retrying every ${RETRY_MIN} min. Log in at http://localhost:6081/vnc.html"
      retry_at=$(( now + RETRY_MIN * 60 ))
    fi
    continue
  fi
  [ "$recoveries" -ge "$MAX_RECOVERIES" ] && { alert "Recovery limit ($MAX_RECOVERIES) reached; supervision stopped"; exit 1; }

  if daemon_up && bridge_up; then bridge_fails=0; else bridge_fails=$((bridge_fails + 1)); fi
  if [ "$now" -ge "$retry_at" ] && [ "$bridge_fails" -ge "$BRIDGE_FAIL_MIN" ]; then
    bridge_fails=0
    if recover "bridge/Docker unavailable" "D12"; then
      read ok auth other < <(counts); auth_floor=$auth; last_change=$(date +%s)
    else
      alert "MT5 bridge could not be restored; retrying every ${RETRY_MIN} min. Check Docker / log in at http://localhost:6081/vnc.html"
      retry_at=$(( now + RETRY_MIN * 60 ))
    fi
    continue
  fi

  if [ "$auth" -gt "$auth_floor" ] && [ "$now" -ge "$retry_at" ]; then
    if recover "MT5 authorisation drop" "D11"; then
      read ok auth other < <(counts); auth_floor=$auth; last_change=$(date +%s)
    else
      alert "MT5 authorisation could not be restored; retrying every ${RETRY_MIN} min. Log in at http://localhost:6081/vnc.html"
      retry_at=$(( now + RETRY_MIN * 60 ))
    fi
    continue
  fi

  if [ "$other" -gt "$other_seen" ]; then
    alert "$((other - other_seen)) new non-infrastructure error rows at $ok completed; needs diagnosis"; other_seen=$other
  fi
  if ! running && [ "$dead_alerted" = 0 ]; then
    alert "Run process exited unexpectedly at $ok completed (infrastructure healthy); needs a manual resume"; dead_alerted=1
  fi
  if [ $(( (now - last_change) / 60 )) -ge $STALL_MIN ] && [ "$stall_alerted" = 0 ]; then
    alert "No episode completed for ${STALL_MIN}+ min at $ok completed (infrastructure healthy)"; stall_alerted=1
  fi
  if [ "$ok" -ge "$next_ms" ]; then
    log "MILESTONE: $ok/432 completed ($(( 100 * ok / 432 ))%); $recoveries auto-recoveries so far"
    next_ms=$(( (ok / 43 + 1) * 43 ))
  fi
done
