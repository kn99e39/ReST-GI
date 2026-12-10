#!/usr/bin/env bash
# WL118K-S detached chain on LabServer69: scene -> tables -> camera evidence -> flat/smooth comparison.
set -Eeuo pipefail
root="$HOME/rest_mis118ks"
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
out="$root/results"
src="$root/repo/experiments/ecro_mis118ks"
mkdir -p "$out" "$root/logs"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase=${1:-all}
state() {
    printf '%s %s phase=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" > "$root/status.tmp"
    mv "$root/status.tmp" "$root/status"
}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$root/logs/gpu.csv" &
monitor=$!
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi; kill "$monitor" 2>/dev/null || true' EXIT
state "RUNNING:$$"
if [[ ! -s "$out/smooth_scene_validation.json" ]]; then
    "$py" -B "$src/smooth_scene118ks.py" "$out" > "$root/logs/scene.log" 2>&1
fi
if [[ "$phase" == scene ]]; then state COMPLETE_SCENE; exit 0; fi
"$py" -B "$src/evidence118ks.py" "$out" > "$root/logs/evidence.log" 2>&1
"$py" -B "$src/compare118ks.py" "$out" > "$root/logs/compare.log" 2>&1
state COMPLETE
