#!/usr/bin/env bash
# WL116B local chain watchdog (execution only; owner request 2026-12-01 "이 chain은 종료 안되게"). It relaunches the UNCHANGED resumable
# chain116b.sh (step markers + per-piece resume of the extensions) when the local chain was terminated from outside. It never relaunches
#   - after a terminal status line (STOP / CHAIN116B END / CHAIN116B COMPLETE / HANDOVER / chainD: / chainE:),
#   - after a FAILED step whose log holds a Python traceback or error (a real failure is reported, not retried),
#   - while any WL116B work is still running (a chain bash step wrapper or an experiments/ecro_sa116 python),
#   - when results/ecro_sa116b/WATCHDOG_OFF exists (handover.sh go creates it before stopping the local chain),
#   - more than MAXR times.
# "Terminated" = no WL116B python and no chain step wrapper in DEAD_CHECKS consecutive checks INTERVAL s apart (every chain step runs
# inside a bash -c "... && touch logs/<step>.done" wrapper or as a python process; gaps between steps last < 1 s).
#   bash watchdog116b.sh          run (launch detached, see the PowerShell line in the WL116B worklog)
#   bash watchdog116b.sh --check  print the current classification and exit
set -u
REPO=/c/Projects/ReST-GI; RES=$REPO/results/ecro_sa116b/primary; ST=$RES/status.txt
LOG=$REPO/results/ecro_sa116b/watchdog.log; OFF=$REPO/results/ecro_sa116b/WATCHDOG_OFF
MAXR=${MAXR:-3}; INTERVAL=${INTERVAL:-60}; DEAD_CHECKS=${DEAD_CHECKS:-3}
w() { echo "$(date '+%F %T') $*" >> "$LOG"; }

procs() {   # prints "<work> <chainbash>": WL116B pythons + step wrappers, and bash processes running a chain script
  powershell.exe -NoProfile -Command "\$a=@(Get-CimInstance Win32_Process); \$w=@(\$a | Where-Object { (\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'experiments[/\\\\]ecro_sa116[/\\\\]') -or (\$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'ecro_sa116b' -and \$_.CommandLine -match 'logs[/\\\\][A-Za-z0-9_]+\.done') }).Count; \$c=@(\$a | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'chain116b\.sh|chain[BCDE]116\.sh' -and \$_.CommandLine -notmatch 'watchdog116b' }).Count; \"\$w \$c\"" | tr -d '\r'
}

classify() {   # terminal | failed_trace | failed_kill | running-state line
  local last; last=$(tail -1 "$ST")
  case "$last" in
    *" STOP "*|*"CHAIN116B END"*|*"CHAIN116B COMPLETE"*|*" HANDOVER "*|*" chainD: "*|*" chainE: "*) echo "terminal"; return;;
    *" FAILED "*)
      local s; s=$(echo "$last" | sed -E 's/^.{19} FAILED ([A-Za-z0-9_]+).*/\1/')
      if [ -f "$RES/logs/$s.log" ] && ! grep -qE "Traceback|Error|error:" "$RES/logs/$s.log"; then echo "failed_kill"; else echo "failed_trace"; fi
      return;;
  esac
  echo "progress"
}

relaunch() {
  powershell.exe -NoProfile -Command "Start-Process -FilePath 'C:\\Program Files\\Git\\bin\\bash.exe' -ArgumentList '-lc \"cd /c/Projects/ReST-GI && bash experiments/ecro_sa116/chain116b.sh results/ecro_sa116b/primary\"' -WindowStyle Hidden"
}

kill_remnants() {   # only after the chain is established dead: a force-killed chain leaves its gpu_util logger subshell behind
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'chain116b\.sh|chain[BCDE]116\.sh' -and \$_.CommandLine -notmatch 'watchdog116b' } | ForEach-Object { 'remnant ' + \$_.ProcessId; Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" | tr -d '\r'
}

if [ "${1:-}" = "--check" ]; then echo "procs(work chainbash)=$(procs) status=$(classify) off=$([ -e "$OFF" ] && echo yes || echo no)"; exit 0; fi

w "WATCHDOG start pid=$$ (MAXR=$MAXR INTERVAL=$INTERVAL DEAD_CHECKS=$DEAD_CHECKS) state: $(procs) / $(classify)"
n=0; dead=0
while true; do
  [ -e "$OFF" ] && { w "WATCHDOG_OFF present: exit"; exit 0; }
  read -r work cb <<< "$(procs)"
  if [ "${work:-1}" != "0" ]; then dead=0; sleep "$INTERVAL"; continue; fi
  c=$(classify)
  case "$c" in
    terminal)     w "chain ended with a terminal status line: exit ($(tail -1 "$ST" | cut -c1-160))"; exit 0;;
    failed_trace) w "chain FAILED with an error in the step log: not relaunched, exit ($(tail -1 "$ST" | cut -c1-160))"; exit 0;;
  esac
  dead=$((dead + 1)); w "no WL116B work running (check $dead/$DEAD_CHECKS, chain bash=$cb, status=$c)"
  if [ "$dead" -ge "$DEAD_CHECKS" ]; then
    [ -e "$OFF" ] && { w "WATCHDOG_OFF present: exit"; exit 0; }
    [ "$n" -ge "$MAXR" ] && { w "relaunch limit $MAXR reached: exit"; exit 0; }
    w "$(kill_remnants | tr '\n' ' ')"
    for f in $(ls -t "$RES"/logs/*.log 2>/dev/null); do [ -e "${f%.log}.done" ] || { cp -p "$f" "$f.before_relaunch_$(date +%m%d_%H%M%S)"; break; }; done
    n=$((n + 1)); echo "$(date '+%F %T') WATCHDOG relaunch $n/$MAXR (chain terminated from outside; status=$c; resumable)" >> "$ST"
    relaunch; w "relaunched chain ($n/$MAXR)"; dead=0; sleep 120
  fi
  sleep "$INTERVAL"
done
