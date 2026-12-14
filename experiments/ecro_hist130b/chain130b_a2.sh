#!/usr/bin/env bash
# WL130B primary chain, Amendments 1-2 resume (protocol hist130b_v1 + amendment1.json + amendment2.json; protocol check by check_amend130b.py). Identical to chain130b.sh except: a qref step
# whose interpreter crashes at exit (Dr.Jit jit_shutdown segfault, rc 139, after the atomic save) is accepted iff its log holds
# "done qref WL" and q_WL.npz loads with a finite Q; completed outputs are skipped by the jobs themselves (resume). Original:, local RTX 5080 (owner placement). One GPU process at a time (Mitsuba / Dr.Jit renders
# never concurrent: WL130 Amendment 1 lesson). protocol check -> tests -> probes (R0 / R1 / R2) + Mitsuba context frames -> maps ->
# readouts -> pixel geometry -> analysis (verdicts) -> package (HTML; PDF printed by Edge headless).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 D01_LOOP_RECORD=0 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1
unset HIST130B_DEV HIST130B_DEVTAG
OUT="$REPO/results/hist130b/primary"
mkdir -p "$OUT/logs"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"
echo "RUNNING start $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN WL130B primary chain AMENDMENTS 1-2 RESUME (pid $$) head $(cd "$REPO" && git rev-parse HEAD)" >> "$LOG"
[ -f "$OUT/logs/vram.tsv" ] || printf "time\tstep\tcard_used_MiB\tstep_dedicated_MiB\tstep_shared_MiB\n" > "$OUT/logs/vram.tsv"
# VRAM guard (no overflow into shared memory): the GPU is shared with other sessions of the owner (e.g. WL132), whose chains have
# 1-s gaps between steps and low-memory start phases, so the card total alone cannot tell idle. A step starts only after three
# consecutive checks 10 s apart that each see (a) no python.exe other than this batch's (command line without 'ecro_hist130b') and
# (b) card memory.used <= GPU_IDLE_MIB. During the step the card total and the step's own dedicated / shared usage (Windows GPU
# Process Memory counters) are sampled every 30 s into logs/vram.tsv.
GPU_IDLE_MIB=3000
GPU_MAX_WAIT_S=21600     # 6 h: then the chain stops (STOPPED wait_gpu) instead of waiting for ever
others() {
  powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ?{ \$_.CommandLine -notmatch 'ecro_hist130b' }).Count" 2>/dev/null | tr -d '\r '
}
wait_gpu() {
  local n=0 ok=0 u o t0=$SECONDS
  while [ $ok -lt 3 ]; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
    o=$(others)
    if [[ "$u" =~ ^[0-9]+$ ]] && [ "$u" -le "$GPU_IDLE_MIB" ] && [ "$o" = "0" ]; then ok=$((ok + 1)); else ok=0; fi
    if [ $((SECONDS - t0)) -gt $GPU_MAX_WAIT_S ]; then
      echo "$(date -Is) STOP: GPU not idle for ${GPU_MAX_WAIT_S} s before $1 (card ${u} MiB, other python.exe ${o})" >> "$LOG"
      echo "STOPPED wait_gpu $1 $(date -Is)" > "$ST"; exit 3
    fi
    [ $ok -ge 3 ] && break
    [ $ok -eq 0 ] && [ $((n % 20)) -eq 0 ] && echo "$(date -Is) WAIT_GPU $1: card ${u} MiB, other python.exe ${o}" >> "$LOG"
    n=$((n + 1)); sleep 10
  done
}
vram_sampler() {   # $1 label, $2 pid of the step's bash subshell
  while kill -0 "$2" 2>/dev/null; do
    local u pids c
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
    c=$(powershell.exe -NoProfile -Command "\$p=(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ?{\$_.CommandLine -match 'ecro_hist130b'}).ProcessId; \$s=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' -EA SilentlyContinue).CounterSamples | ?{ \$i=\$_.InstanceName; \$p | ?{ \$i -match ('pid_'+\$_+'_') } }; \$d=(\$s|?{\$_.Path -match 'dedicated'}|Measure-Object CookedValue -Sum).Sum; \$h=(\$s|?{\$_.Path -match 'shared'}|Measure-Object CookedValue -Sum).Sum; '{0:F0} {1:F0}' -f (\$d/1MB),(\$h/1MB)" 2>/dev/null | tr -d '\r' | tr ' ' '\t')
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$u" "$c" >> "$OUT/logs/vram.tsv"
    sleep 30
  done
}
step() {
  local label="$1"; shift
  local lf="$OUT/logs/$label.log"
  wait_gpu "$label"
  echo "$(date -Is) BEGIN $label: $*" >> "$LOG"
  echo "RUNNING $label $(date -Is)" > "$ST"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> "$OUT/logs/gpu_snapshots.txt" 2>/dev/null
  ( cd "$HERE" && f="$1" && shift && exec "$PY" -u "$HERE/$f" "$@" ) > "$lf" 2>&1 &
  local cp=$!
  vram_sampler "$label" "$cp" &
  local sp=$!
  wait "$cp"
  local rc=$?
  kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
  echo "$(date -Is) END rc=$rc $label" >> "$LOG"
  grep -E "Traceback|Error" "$lf" | grep -v "jit_shutdown" | tail -3 >> "$LOG"
  if [ $rc -ne 0 ] && [[ "$label" == qref_* ]]; then
    local w="${label#qref_}"
    if grep -q "done qref $w" "$lf" && "$PY" -c "import numpy as np,sys; q=np.load(sys.argv[1])['Q']; sys.exit(0 if np.isfinite(q).all() and q.size else 1)" "$(cygpath -w "$OUT/probe/q_$w.npz")"; then
      echo "$(date -Is) ACCEPT $label rc=$rc: exit-time crash after 'done qref $w'; q_$w.npz loads, finite (Amendment 1)" >> "$LOG"
      rc=0
    fi
  fi
  if [ $rc -ne 0 ]; then
    echo "FAILED $label $(date -Is)" > "$ST"
    exit 1
  fi
}
WLS="S128 S129 L132 L155"
step protocol_check check_amend130b.py
step tests tests130b.py
if ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['all_pass'] else 1)" "$(cygpath -w "$OUT/tests/tests.json")"; then
  echo "$(date -Is) STOP: a focused test failed (tests.json)" >> "$LOG"; echo "STOPPED tests $(date -Is)" > "$ST"; exit 2
fi
for w in $WLS; do
  step "probe_${w}_s0" probe130b.py probe "$w" 0
  step "probe_${w}_s1" probe130b.py probe "$w" 1
  step "qref_${w}" probe130b.py qref "$w"
done
for w in $WLS; do step "maps_$w" stack130b.py maps "$w"; done
for w in $WLS; do step "readout_$w" stack130b.py readout "$w"; done
for w in $WLS; do step "pixgeom_$w" stack130b.py pixgeom "$w"; done
step analysis analyze130b.py
step package package130b.py
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
if [ -x "$EDGE" ]; then
  W="$(cygpath -w "$REPO/evaluation/130B")"
  "$EDGE" --headless=new --disable-gpu --no-pdf-header-footer --user-data-dir="$(cygpath -w "$OUT/edge_profile")" \
    --print-to-pdf="$W\\index.pdf" "file:///$(echo "$W\\index.html" | sed 's#\\#/#g')" >> "$LOG" 2>&1 &
  ep=$!; ( sleep 300; kill "$ep" 2>/dev/null ) & kp=$!
  wait "$ep"; prc=$?; kill "$kp" 2>/dev/null
  echo "$(date -Is) PDF rc=$prc" >> "$LOG"
fi
echo "DONE $(date -Is)" > "$ST"
echo "$(date -Is) DONE" >> "$LOG"
