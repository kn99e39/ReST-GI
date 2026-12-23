#!/bin/bash
# WL140 requalification: after the chain has ended, rerun the steps that stopped (three failed attempts) and the
# score of their run, by running the chain again (it skips every step that has its ok marker). Writes COMPLETE.
set -u
ROOT=$HOME/rest_coflo140
RQ=$ROOT/requal2
ST=$RQ/run.status
for pass in 1 2; do
  while [ "$(grep -c '^DONE' "$ST" || true)" -lt "$pass" ]; do sleep 60; done
  missing=$(grep '^STOPPED' "$ST" | awk '{print $2}' | sort -u | while read -r n; do [ -f "$RQ/logs/$n.ok" ] || echo "$n"; done)
  [ -z "$missing" ] && break
  echo "REPAIR pass $pass: $(echo $missing)" >> "$ST"
  for n in $missing; do rm -f "$RQ/logs/${n%%_*}_score.ok"; done
  bash "$RQ/chain.sh" >> "$RQ/chain.out" 2>&1
done
echo "COMPLETE $(date -Is)" >> "$ST"
