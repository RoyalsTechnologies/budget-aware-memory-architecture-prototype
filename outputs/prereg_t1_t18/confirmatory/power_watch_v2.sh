#!/bin/bash
# Power watcher v2: alert when the Mac leaves AC power; at PAUSE_PCT on battery,
# freeze the run and supervisor (SIGSTOP, not a resume) so the battery is not
# drained into a hard shutdown mid-episode. Resume stays manual (kill -CONT),
# because a sleep while frozen can kill the MT5 bridge and must be checked first.
R=/Users/macintosh/development/budget-aware-memory-architectures-prototype/outputs/prereg_t1_t18/confirmatory
LOG=$R/supervisor.log
PAUSE_PCT=25
on_batt=0; paused=0
notify() { osascript -e "display notification \"$1\" with title \"BA-HAM confirmatory run\" sound name \"Sosumi\"" >/dev/null 2>&1; }
while pgrep -f "[s]upervise_" >/dev/null; do
  batt=$(pmset -g batt)
  pct=$(echo "$batt" | grep -o '[0-9]*%' | head -1 | tr -d '%')
  if echo "$batt" | grep -q "Battery Power"; then
    if [ "$on_batt" = 0 ]; then
      echo "$(date -u +%FT%TZ) ALERT: on battery power (${pct}%); reconnect the charger" >> "$LOG"
      notify "Mac is on battery (${pct}%). Plug in the charger; the run pauses itself at ${PAUSE_PCT}%."
      on_batt=1
    fi
    if [ "$paused" = 0 ] && [ -n "$pct" ] && [ "$pct" -le "$PAUSE_PCT" ]; then
      run=$(pgrep -f "[r]un_preregistered_t1_t18" | head -1); sup=$(pgrep -f "[s]upervise_" | head -1)
      if [ -n "$run" ]; then
        rpg=$(ps -o pgid= -p "$run" | tr -d ' '); spg=$(ps -o pgid= -p "$sup" | tr -d ' ')
        kill -STOP -- -"$spg" -"$rpg" && echo "$rpg $spg" > "$R/paused_pgids"
        echo "$(date -u +%FT%TZ) AUTO-PAUSED at ${pct}% battery (SIGSTOP run pgid $rpg, supervisor pgid $spg); not a resume" >> "$LOG"
        notify "Battery ${pct}%: run auto-paused. Plug in, then ask Claude to resume (MT5 must be checked first)."
        paused=1
      fi
    fi
  else
    [ "$on_batt" = 1 ] && echo "$(date -u +%FT%TZ) AC power restored" >> "$LOG"
    on_batt=0
  fi
  [ -f "$R/paused_pgids" ] || paused=0
  sleep 30
done
