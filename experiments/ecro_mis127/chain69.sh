#!/usr/bin/env bash
set -Eeuo pipefail
w="$HOME/rest_mis127"
src="$w/repo/experiments/ecro_mis127"
python="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
out="$w/results"
phase=${1:-qualify}
mkdir -p "$out" "$w/logs"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
unset WL102_AREA_FLOOR WL114A_DEV WL118B_ORIG_LOOP
state() { printf '%s %s phase=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" >"$w/status.tmp"; mv "$w/status.tmp" "$w/status"; }
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >>"$w/logs/gpu.csv" &
monitor=$!
trap 'rc=$?; if ((rc)); then state "FAILED:$rc"; fi; kill "$monitor" 2>/dev/null || true' EXIT
state "RUNNING:$$"
for scene in bmw lr3; do
    if [[ ! -s "$out/qualification_$scene.json" ]]; then
        "$python" -B "$src/qualify127.py" "$out" "$scene" >"$w/logs/qualification_$scene.log" 2>&1
    fi
done
if [[ "$phase" == qualify ]]; then state COMPLETE_QUALIFICATION; exit 0; fi
if [[ "$phase" == all ]]; then
    "$python" -B "$src/experiment127.py" "$out" >"$w/logs/experiment.log" 2>&1
    state COMPLETE
    exit 0
fi
exit 2
