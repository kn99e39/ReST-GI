#!/usr/bin/env bash
set -euo pipefail
b="$HOME/rest_high118g"
src="$b/repo/experiments/ecro_high118g"
mkdir -p "$b/logs" "$b/results"
phase="${1:-prepare}"
tier="${2:-0}"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
gpu="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
lr3="$HOME/venvs/transgi/bin/python"
status() {
    printf '%s %s phase=%s tier=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" "$tier" > "$b/status.tmp"
    mv "$b/status.tmp" "$b/status"
}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$b/logs/gpu.csv" &
monitor=$!
exitreport() {
    rc=$?
    if [[ "$rc" != 0 ]]; then status "FAILED:$rc"; fi
    kill "$monitor" 2>/dev/null || true
}
trap exitreport EXIT
status "RUNNING:$$"
workers=()
options=()
if [[ "${WL118G_MATERIALIZE:-0}" == 1 ]]; then options=(--materialize); fi
if [[ "${WL118G_GROUP:-1}" == 4 ]]; then options+=(--group 4); fi
scenes=("${@:3}")
if [[ "${#scenes[@]}" == 0 ]]; then scenes=(bmw lr3 sharp); fi
for scene in "${scenes[@]}"; do
    interpreter="$gpu"
    if [[ "$scene" == lr3 ]]; then interpreter="$lr3"; fi
    suffix=""
    if [[ "$phase" == *3d ]]; then suffix="_3d"; fi
    if [[ "$phase" == parallel* ]]; then
        mode=measure
        if [[ "$phase" == parallel3d ]]; then mode=3d; fi
        for replica in 0 1 2 3; do
            "$interpreter" -B "$src/diagnose118g.py" "$scene" "$b/results/$scene$suffix" --phase "$mode" --tier "$tier" --replica "$replica" "${options[@]}" \
                > "$b/logs/${phase}_${tier}_${scene}_$replica.log" 2>&1 &
            workers+=("$!")
        done
        continue
    fi
    "$interpreter" -B "$src/diagnose118g.py" "$scene" "$b/results/$scene$suffix" --phase "$phase" --tier "$tier" "${options[@]}" \
        > "$b/logs/${phase}_${tier}_$scene.log" 2>&1 &
    workers+=("$!")
done
rc=0
for worker in "${workers[@]}"; do wait "$worker" || rc=$?; done
if [[ "$rc" != 0 ]]; then exit "$rc"; fi
status "COMPLETE"
