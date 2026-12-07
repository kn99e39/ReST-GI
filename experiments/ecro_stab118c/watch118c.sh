#!/bin/bash
# WL118C session watcher (watch only; never starts work). Exits with a reason when: done marker, FAILED, chain process gone,
# GPU idle >= 3 min (after the chain's GPU work has begun), chain.log stale >= 20 min, or max wait reached.
#   bash watch118c.sh <results dir on 69> <done marker name> <chain script name> [max_minutes]
R=$1; DONE=$2; CH=$3; MAX=${4:-600}
idle=0; t=0
while true; do
  out=$(ssh -o ConnectTimeout=20 LabServer69 "cd $R 2>/dev/null; [ -e $DONE ] && echo DONE; [ -e FAILED ] && echo FAILED; pgrep -u nd -f '[b]ash .*$CH' > /dev/null || echo NOCHAIN; \
      nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1; echo AGE \$(( \$(date +%s) - \$(stat -c %Y logs/chain.log) ))" 2>/dev/null)
  echo "$(date +%T) $(echo $out | tr '\n' ' ')"
  case "$out" in *DONE*) echo "EXIT done"; exit 0;; *FAILED*) echo "EXIT failed"; exit 0;; *NOCHAIN*) echo "EXIT nochain"; exit 0;; esac
  u=$(echo "$out" | sed -n 's/^\([0-9]\+\)$/\1/p' | head -1)
  if [ -n "$u" ] && [ "$u" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 3 ] && { echo "EXIT gpu_idle"; exit 0; }
  age=$(echo "$out" | sed -n 's/.*AGE \([0-9]\+\).*/\1/p')
  [ -n "$age" ] && [ "$age" -gt 3600 ] && { echo "EXIT stale_log $age"; exit 0; }
  t=$((t + 1)); [ $t -ge $MAX ] && { echo "EXIT max_wait"; exit 0; }
  sleep 60
done
