#!/usr/bin/env bash
# WL116B local pause / resume (execution only; owner approval 2026-12-01: free the RTX 5080 completely for the WL117 local timing run,
# without material loss to WL116B). Nothing here changes estimator semantics:
#   - extensions save their state after every 256-sample piece (stageA116b *.partial: W/S sums + piece list with seeds; CURRENT replaced
#     atomically, older files deleted only afterwards) and the piece line is printed only after that save; a resumed extension restores
#     the piece list, so the following pieces use the same seeds (FAMILY + 100 i + 4 m) and the same summation order as an uninterrupted
#     run (integer W exact, float32 S added in the same order);
#   - pause waits for the next piece boundary (or, for the last piece of a geometry, the EXTEND line written after the final save), so
#     no completed sample is lost; the cost is the reload on resume (~1-2 min);
#   - every other chain step restarts from its marker (logs/*.done).
#   bash pause116b.sh check            show the active step, its last line and the WL116B processes / VRAM (no change)
#   bash pause116b.sh pause  "reason"  WATCHDOG_OFF, wait for the boundary (max MAXWAIT s), stop the chain, verify VRAM is released
#   bash pause116b.sh resume "reason"  relaunch the unchanged chain + watchdog (refuses if any WL116B process is still running)
set -u
REPO=/c/Projects/ReST-GI; RES=$REPO/results/ecro_sa116b/primary; ST=$RES/status.txt; OFF=$REPO/results/ecro_sa116b/WATCHDOG_OFF
MAXWAIT=${MAXWAIT:-900}
cd "$REPO" || exit 1

PSSEL="Get-CimInstance Win32_Process | Where-Object { (\$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'chain116b\.sh|chain[BCDE]116\.sh|ecro_sa116b[/\\\\]primary[/\\\\]logs[/\\\\][A-Za-z0-9_]+\.done' -and \$_.CommandLine -notmatch 'watchdog116b|pause116b') -or (\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'experiments[/\\\\]ecro_sa116[/\\\\]') }"
procs() { powershell.exe -NoProfile -Command "$PSSEL | ForEach-Object { '{0} {1} {2}' -f \$_.ProcessId, \$_.Name, \$_.CommandLine.Substring(0, [math]::Min(110, \$_.CommandLine.Length)) }" | tr -d '\r'; }
nwork() { powershell.exe -NoProfile -Command "@($PSSEL).Count" | tr -d '\r'; }
vram() {
  echo "GPU total used: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
  powershell.exe -NoProfile -Command "Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples | Where-Object { \$_.CookedValue -gt 100MB } | Sort-Object CookedValue -Descending | ForEach-Object { \$id = [int](\$_.InstanceName -replace '^pid_(\d+)_.*','\$1'); \$p = Get-Process -Id \$id -ErrorAction SilentlyContinue; '  pid {0} {1}: {2} MiB' -f \$id, \$p.ProcessName, [int](\$_.CookedValue / 1MB) }" | tr -d '\r'
}
active_log() {   # the newest step log without its .done marker
  for f in $(ls -t "$RES"/logs/*.log 2>/dev/null); do [ -e "${f%.log}.done" ] || { echo "$f"; return; }; done
}

case "${1:-}" in
  check)
    L=$(active_log); echo "active step: ${L:-none}"; [ -n "$L" ] && tail -2 "$L"
    echo "WL116B processes:"; procs; vram; [ -e "$OFF" ] && echo "WATCHDOG_OFF present"; true ;;
  pause)
    reason=${2:-"owner-approved pause"}
    touch "$OFF"; echo "$(date '+%F %T') WATCHDOG_OFF set (pause requested: $reason)"
    L=$(active_log); last=""
    case "$(basename "${L:-x}")" in
      ext*_[0-9]*.log)
        N=$(basename "$L" .log | sed -E 's/.*_([0-9]+)$/\1/'); n0=$(grep -cE "^  piece |^EXTEND " "$L"); t=0
        echo "waiting for the next piece boundary in $(basename "$L") (N=$N, max $MAXWAIT s)"
        while [ "$t" -lt "$MAXWAIT" ]; do
          n1=$(grep -cE "^  piece |^EXTEND " "$L")
          if [ "$n1" -gt "$n0" ]; then
            last=$(grep -E "^  piece |^EXTEND " "$L" | tail -1)
            case "$last" in "  piece "*" $N "*) n0=$n1;; *) break;; esac   # last piece: wait for the EXTEND line (final save done)
          fi
          sleep 2; t=$((t + 2))
        done
        [ -z "$last" ] && last="(no boundary within $MAXWAIT s: at most one piece is recomputed)";;
      *) last="(active step $(basename "${L:-none}") is not an extension: it restarts from its marker)";;
    esac
    echo "boundary: $last"
    powershell.exe -NoProfile -Command "$PSSEL | ForEach-Object { 'stop ' + \$_.ProcessId + ' ' + \$_.Name; Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" | tr -d '\r'
    echo "$(date '+%F %T') PAUSE ($reason; resumable; WATCHDOG_OFF set) after: $(echo "$last" | sed 's/^ *//' | cut -c1-120)" >> "$ST"
    for i in 1 2 3 4 5 6; do [ "$(nwork)" = "0" ] && break; sleep 5; done
    echo "remaining WL116B processes: $(nwork)"; sleep 3; vram ;;
  resume)
    reason=${2:-"owner-approved resume"}
    [ "$(nwork)" = "0" ] || { echo "WL116B processes still running; not relaunching:"; procs; exit 1; }
    L=$(active_log); [ -n "$L" ] && cp -p "$L" "$L.before_resume_$(date +%m%d_%H%M%S)"   # the chain's step() truncates the step log
    rm -f "$OFF"; echo "$(date '+%F %T') RESUME ($reason)" >> "$ST"
    powershell.exe -NoProfile -Command "Start-Process -FilePath 'C:\\Program Files\\Git\\bin\\bash.exe' -ArgumentList '-lc \"cd /c/Projects/ReST-GI && bash experiments/ecro_sa116/chain116b.sh results/ecro_sa116b/primary\"' -WindowStyle Hidden"
    sleep 90; L=$(active_log); echo "active step: ${L:-none}"; [ -n "$L" ] && tail -3 "$L"
    powershell.exe -NoProfile -Command "Start-Process -FilePath 'C:\\Program Files\\Git\\bin\\bash.exe' -ArgumentList '-lc \"cd /c/Projects/ReST-GI && bash experiments/ecro_sa116/srv116b/watchdog116b.sh\"' -WindowStyle Hidden"
    sleep 5; tail -1 "$REPO/results/ecro_sa116b/watchdog.log"; vram ;;
  *) sed -n 2,15p "$0" ;;
esac
