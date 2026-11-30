#!/usr/bin/env bash
# WL113 reservation of the LabServer69 RTX 3090 after the TransGI b37 chain (owner decision 2026-11-30).
# Loads no GPU library (nvidia-smi, ps, tmux, grep only) and holds no device memory while waiting.
# Start when ALL hold:  (1) "B37_DONE" stamped at or after 2026-11-30 22:03:31 in ~/TransGI-Reproduction-data/logs/b37.log
#                       (2) no scripts/b37/run_b37.sh process   (3) no tmux session named b37*
#                       (4) no GPU compute process for 120 consecutive seconds
# Fallback (b37 ended without its marker, e.g. a crash): (2) and (3) and no GPU compute process for 30 consecutive minutes.
# Then execs chain113.sh. Usage (detached): setsid nohup bash reserve113.sh > ~/rest_rep113/reserve.log 2>&1 < /dev/null &
set -u
R=~/rest_rep113
B37LOG=~/TransGI-Reproduction-data/logs/b37.log
SINCE='2026-11-30 22:03:31'
ST=$R/reserve.status
say() { echo "$(date '+%F %T') $*" >> "$ST"; }
echo $$ > $R/reserve.pid
say "RESERVE START pid $$ (waiting for b37)"
done_marker() { awk -v s="$SINCE" '$3 == "B37_DONE" && ($1 " " $2) >= s {f = 1} END {exit !f}' "$B37LOG" 2>/dev/null; }
b37_alive() { pgrep -u "$(id -u)" -f 'scripts/b37/run_b37.sh' > /dev/null 2>&1 || tmux ls -F '#{session_name}' 2>/dev/null | grep -q '^b37'; }
gpu_busy() { local p; p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null) || return 0; [ -n "$(echo "$p" | tr -d '[:space:]')" ]; }
idle=0; last=""; n=0
while true; do
  if b37_alive; then idle=0; cat="b37 running"
  elif gpu_busy; then idle=0; cat="b37 gone, GPU busy (foreign)"
  else idle=$((idle + 10)); cat="b37 gone, GPU idle"; fi
  if [ "$cat" = "b37 gone, GPU idle" ]; then
    if done_marker && [ $idle -ge 120 ]; then say "START: B37_DONE seen, GPU idle ${idle}s"; break; fi
    if ! done_marker && [ $idle -ge 1800 ]; then say "START (fallback): no b37 process / tmux, no B37_DONE, GPU idle ${idle}s"; break; fi
  fi
  if [ "$cat" != "$last" ] || [ $((n % 60)) -eq 0 ]; then say "$cat (idle ${idle}s, marker $(done_marker && echo yes || echo no))"; fi
  last=$cat; n=$((n + 1))
  sleep 10
done
exec bash $R/repo/experiments/ecro_rep113/lab69/chain113.sh
