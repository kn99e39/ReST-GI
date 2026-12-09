#!/usr/bin/env bash
set -euo pipefail
root="$HOME/rest_mis118k"
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
out="$root/results"
src="$root/repo/experiments/ecro_mis118k"
mkdir -p "$out" "$root/logs"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase=${1:-qualify}
state() {
    printf '%s %s phase=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" > "$root/status.tmp"
    mv "$root/status.tmp" "$root/status"
}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$root/logs/gpu.csv" &
monitor=$!
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi; kill "$monitor" 2>/dev/null || true' EXIT
state "RUNNING:$$"
if [[ ! -s "$out/owner_scene_validation.json" ]]; then
    "$py" -B "$src/owner_scene118k.py" "$out" > "$root/logs/owner_scene_validation.log" 2>&1
fi
if [[ "$phase" == owner-scenes ]]; then state COMPLETE_OWNER_SCENES; exit 0; fi
if [[ ! -s "$out/qualification.json" ]]; then
    "$py" -B "$src/qualify118k.py" "$out" > "$root/logs/qualify.log" 2>&1
fi
if [[ "$phase" == qualify ]]; then state COMPLETE_QUALIFICATION; exit 0; fi
[[ "$phase" == evidence ]]
for variant in original opaque; do
    "$py" -B "$src/evidence118k.py" "$out" "$variant" > "$root/logs/${variant}.log" 2>&1
done
state COMPLETE_EVIDENCE
