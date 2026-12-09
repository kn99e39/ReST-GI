#!/usr/bin/env bash
set -euo pipefail
b="$HOME/rest_high118h"
src="$b/repo/experiments/ecro_high118h"
mkdir -p "$b/logs" "$b/results/point" "$b/results/native"
phase="${1:-prepare}"
selection="${2:-both}"
tier="${3:-0}"
workers=()
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
status() {
    printf '%s %s phase=%s selection=%s tier=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" "$selection" "$tier" > "$b/status_$phase.tmp"
    mv "$b/status_$phase.tmp" "$b/status_$phase"
}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$b/logs/gpu_$phase.csv" &
monitor=$!
finish() {
    rc=$?
    if [[ "$rc" != 0 ]]; then status "FAILED:$rc"; fi
    kill "$monitor" 2>/dev/null || true
}
trap finish EXIT
status "RUNNING:$$"
case "$phase" in
    prepare)
        "$py" -B "$src/address118h.py" "$b/results/point" > "$b/logs/prepare.log" 2>&1
        ;;
    point)
        layouts=("$selection")
        if [[ "$selection" == both ]]; then layouts=(parent volume); fi
        for replica in 0 1 2 3; do
            (
                set -e
                for layout in "${layouts[@]}"; do
                    "$py" -B "$src/address118h.py" "$b/results/point" --layout "$layout" --replica "$replica" --tier "$tier"
                done
            ) > "$b/logs/point_${selection}_${tier}_$replica.log" 2>&1 &
            workers+=("$!")
        done
        ;;
    audit)
        "$py" -B "$src/native118h.py" "$b/results/native" --audit > "$b/logs/native_audit.log" 2>&1
        ;;
    native)
        for job in 0 1; do
            "$py" -B "$src/native118h.py" "$b/results/native" --half "$job" > "$b/logs/native_half_$job.log" 2>&1 &
            workers+=("$!")
        done
        ;;
    *) exit 2 ;;
esac
rc=0
for w in "${workers[@]}"; do wait "$w" || rc=$?; done
if [[ "$rc" != 0 ]]; then exit "$rc"; fi
status COMPLETE
