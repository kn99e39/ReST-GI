#!/bin/bash
# WL140 run management on LabServer69: stops a step of this batch that stands still in Dr.Jit's allocator.
#
# Observed 2026-12-23 (worklog 5.5): two LR3 state builds side by side filled the card (24,249 MiB); Dr.Jit 0.4.6
# printed its allocation-cache flush warning and both processes then spun in jitc_malloc (pthread_spin_lock) with
# the GPU at 0 % for 2 h 37 min. A chain step has no way to notice that.
#
# Rule: the GPU reads 0 % on ten consecutive polls (one per minute) while compute processes exist -> every such
# process of this user whose working directory lies under ~/rest_coflo140 is sampled three times, 20 s apart
# (gdb, innermost three frames). A process that shows jitc_malloc in all three samples is ended (SIGTERM); its chain
# step then records FAIL and takes its next attempt. Nothing else is touched. Log: ~/rest_coflo140/watchdog.log
set -u
ROOT=$HOME/rest_coflo140
LOG=$ROOT/watchdog.log
echo "$(date -Is) START pid $$" >> "$LOG"
idle=0
while true; do
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  if [ -n "$pids" ] && [ "$util" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  if [ "$idle" -ge 10 ]; then
    for p in $pids; do
      [ "$(stat -c %U "/proc/$p" 2>/dev/null)" = "$(id -un)" ] || continue
      case "$(readlink "/proc/$p/cwd" 2>/dev/null)" in "$ROOT"/*) ;; *) continue ;; esac
      hit=0
      for k in 1 2 3; do
        timeout 120 gdb -p "$p" -batch -ex "bt 3" 2>/dev/null | grep -q "jitc_malloc" && hit=$((hit + 1))
        sleep 20
      done
      echo "$(date -Is) idle 10 min, pid $p: jitc_malloc in $hit of 3 samples: $(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-200)" >> "$LOG"
      if [ "$hit" = 3 ]; then
        kill "$p" 2>/dev/null && echo "$(date -Is) ENDED pid $p" >> "$LOG"
      fi
    done
    idle=0
  fi
  sleep 60
done
