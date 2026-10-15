#!/bin/bash
# Restart the MT5 bridge between episodes (resets Wine's CPU spin) and resume the run.
# Waits for the next completed episode so no in-progress work is lost.
REPO=/Users/macintosh/development/budget-aware-memory-architectures-prototype
R=$REPO/outputs/prereg_t1_t18/confirmatory
LOG=$R/supervisor.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

f=$R/steering_off/summary.json
m0=$(stat -f %m "$f")
log "bridge maintenance armed: waiting for the current episode to finish"
for i in $(seq 1 1080); do  # up to 90 min
  [ "$(stat -f %m "$f")" != "$m0" ] && break
  sleep 5
done

pkill -TERM -f "[s]upervise_detached"
pkill -TERM -f "[r]un_preregistered_t1_t18"; pkill -TERM -f "[b]aham.cli forex-eval"; sleep 5
pkill -KILL -f "[b]aham.cli forex-eval" 2>/dev/null
log "bridge maintenance: run and supervisor stopped at episode boundary; restarting siliconmt5 (Wine CPU spin; D12-class infrastructure, not counted)"

timeout 120 docker restart siliconmt5 >/dev/null 2>&1
for i in $(seq 1 18); do
  timeout 20 docker ps --format '{{.Names}} {{.Status}}' | grep -q "siliconmt5.*healthy" && break; sleep 10
done
sleep 45

cd "$R" && START_LABEL="after bridge maintenance restart (Wine CPU spin; D12-class, not counted)" \
  nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' bash supervise_detached.sh >/dev/null 2>&1 < /dev/null &
log "bridge maintenance: supervisor relaunched (it verifies MT5 authorisation, then resumes the run)"
