#!/bin/bash
# Alert once whenever the Mac leaves AC power while the confirmatory run is going.
LOG=/Users/macintosh/development/budget-aware-memory-architectures-prototype/outputs/prereg_t1_t18/confirmatory/supervisor.log
on_batt=0
while pgrep -f "[s]upervise_" >/dev/null; do  # lives as long as a supervisor does
  if pmset -g batt | grep -q "Battery Power"; then
    if [ "$on_batt" = 0 ]; then
      pct=$(pmset -g batt | grep -o '[0-9]*%' | head -1)
      echo "$(date -u +%FT%TZ) ALERT: on battery power ($pct); reconnect the charger" >> "$LOG"
      osascript -e "display notification \"Mac is on battery ($pct). Plug in the charger or the run will stop.\" with title \"BA-HAM confirmatory run\" sound name \"Sosumi\"" >/dev/null 2>&1
      on_batt=1
    fi
  else
    [ "$on_batt" = 1 ] && echo "$(date -u +%FT%TZ) AC power restored" >> "$LOG"
    on_batt=0
  fi
  sleep 30
done
