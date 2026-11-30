#!/usr/bin/env bash
# WL113 chain on LabServer69 (RTX 3090). Runs the steps of lab69/steps113.txt in order; the file is re-read after every step,
# so later stages are appended by redeploying the code (deploy113.sh) without re-arming. A finished step leaves
# OUT/chain/<name>.done and is never rerun. A failing step stops the chain (no automatic retry; the step is fixed and the chain
# relaunched by hand). With no pending step the chain waits (no GPU library loaded) for new steps for up to 3 days.
# Concurrency: the GPU stays shared; other users' processes are not touched and this chain does not kill itself for them.
set -u
R=~/rest_rep113
REPO=$R/repo
HERE=$REPO/experiments/ecro_rep113
OUT=$REPO/results/ecro_rep113
STEPS=$HERE/lab69/steps113.txt
PY=${REP113_PY:-$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python}
export REP113_OUT=$OUT CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
mkdir -p $OUT/chain $OUT/logs
ST=$R/chain.status
say() { echo "$(date '+%F %T') $*" >> "$ST"; }
echo $$ > $R/chain.pid
say "CHAIN START pid $$"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> $OUT/logs/gpu_util.csv 2>/dev/null; sleep 10; done ) &
GL=$!; trap 'kill $GL 2>/dev/null' EXIT
waited=0
while true; do
  next=""
  while IFS=$'\t' read -r name args; do
    [ -z "$name" ] && continue; case "$name" in \#*) continue;; esac
    [ -e $OUT/chain/$name.done ] || { next="$name"; nargs="$args"; break; }
  done < "$STEPS"
  if [ -z "$next" ]; then
    [ $waited -eq 0 ] && say "IDLE: no pending step (waiting for new steps)"
    waited=$((waited + 60)); [ $waited -ge 259200 ] && { say "EXIT: no new step for 3 days"; exit 0; }
    sleep 60; continue
  fi
  waited=0
  say "STEP $next start: $nargs"
  t0=$(date +%s)
  ( cd $HERE && eval "$PY -B $nargs" ) > $OUT/logs/$next.log 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "FAILED $next rc=$rc after $(( $(date +%s) - t0 )) s: $(tail -2 $OUT/logs/$next.log | tr '\n' ' ' | cut -c1-300)"; exit 1; fi
  touch $OUT/chain/$next.done
  say "STEP $next done in $(( $(date +%s) - t0 )) s: $(tail -1 $OUT/logs/$next.log | cut -c1-200)"
done
