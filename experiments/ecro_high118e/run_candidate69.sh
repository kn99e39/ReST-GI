#!/usr/bin/env bash
# Detached LabServer69 supervisor. Inputs stay in the retained native directories.
set -euo pipefail
BASE="$HOME/rest_high118e"
R="$BASE/stageC"
REPO="$BASE/repo"
SRC="$REPO/experiments/ecro_high118e"
PY="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
PYL="$HOME/venvs/transgi/bin/python"
BXML="$HOME/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml"
BCAM="$HOME/rest_stab118c/bmw/scene_v2/export_bmw118b.json"
LXML="$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml"
LCAM="$SRC/protocol/lr3_development_views.json"
FIX="$REPO/experiments/ecro_nearmirror93e/scene.json"
LOG="$R/logs"
mkdir -p "$LOG" "$REPO/results/ecro_high118e"
cd "$REPO"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
unset WL118B_ORIG_LOOP WL114A_DEV
state() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$R/status.tmp"
    mv "$R/status.tmp" "$R/status"
    cat "$R/status" >> "$LOG/chain.log"
}
pid=""
workers=()
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$LOG/gpu.csv" 2>&1 &
monitor=$!
finish() {
    rc=$?
    if test "$rc" -ne 0; then state "FAILED rc=$rc job_pid=${pid:-none}"; fi
    kill "$monitor" 2>/dev/null || true
}
trap finish EXIT
interrupt() {
    if test -n "$pid"; then kill "$pid" 2>/dev/null || true; fi
    for worker in "${workers[@]}"; do kill "$worker" 2>/dev/null || true; done
    exit 143
}
trap interrupt TERM INT
child() {
    label=$1
    shift
    "$@" > "$LOG/$label.out" 2> "$LOG/$label.err" &
    pid=$!
    state "RUNNING $label child_pid=$pid launcher_pid=$$"
    wait "$pid"
    pid=""
}
state "START commit=$(cat "$BASE/FROZEN_COMMIT") launcher_pid=$$"
if test ! -s "$R/contract_tests.json"; then
    child contracts "$PY" -B "$SRC/test118e.py" --gpu --out "$R/contract_tests.json"
fi
if test ! -s "$R/smoke_bmw/native_replay.json" || test ! -s "$R/smoke_bmw/frame_0_4.npz"; then
    child smoke_bmw "$PY" -B "$SRC/spatial118e.py" bmw "$BXML" "$BCAM" "$R/smoke_bmw" --smoke
fi
if test ! -s "$R/smoke_lr3/native_replay.json" || test ! -s "$R/smoke_lr3/frame_0_0.npz"; then
    child smoke_lr3 "$PYL" -B "$SRC/spatial118e.py" lr3 "$LXML" "$LCAM" "$R/smoke_lr3" --smoke
fi
replica_stages() {
    local replica=$1
    local render_pid=""
    trap - EXIT
    trap 'if test -n "$render_pid"; then kill "$render_pid" 2>/dev/null || true; fi; exit 143' TERM INT
    "$PY" -B "$SRC/spatial118e.py" bmw "$BXML" "$BCAM" "$R/bmw" --replica "$replica" &
    render_pid=$!
    wait "$render_pid" || return $?
    "$PYL" -B "$SRC/spatial118e.py" lr3 "$LXML" "$LCAM" "$R/lr3" --replica "$replica" &
    render_pid=$!
    wait "$render_pid"
}
for replica in 0 1 2 3; do
    replica_stages "$replica" > "$LOG/static_replica_$replica.out" 2> "$LOG/static_replica_$replica.err" &
    workers+=("$!")
done
state "RUNNING static_replicas worker_pids=${workers[*]} launcher_pid=$$"
static_rc=0
for worker in "${workers[@]}"; do
    wait "$worker" || static_rc=$?
done
workers=()
if test "$static_rc" -ne 0; then exit "$static_rc"; fi
if "$PY" -B "$SRC/decide_spatial118e.py" "$R" > "$LOG/static_gate.out" 2> "$LOG/static_gate.err"; then
    state "STATIC_PASS"
else
    rc=$?
    if test "$rc" -eq 10; then
        state "STOP_STATIC_GATE"
        exit 0
    fi
    exit "$rc"
fi
child sharp_fixture "$PY" -B "$SRC/spatial118e.py" sharp "$FIX" "$FIX" "$R/sharp"
child rigid_bmw "$PY" -B "$SRC/spatial118e.py" bmw "$BXML" "$BCAM" "$R/rigid" --rigid-from "$R/bmw"
child auxiliary_gate "$PY" -B "$SRC/decide_spatial118e.py" "$R" --auxiliary
state "COMPLETE_ORACLE_QUALIFICATION"
