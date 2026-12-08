#!/usr/bin/env bash
set -euo pipefail
base="$HOME/rest_high118f"
src="$base/repo/experiments/ecro_high118f"
old="$HOME/rest_high118e/stageC"
out="$base/results"
logs="$base/logs"
mkdir -p "$out" "$logs"
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
pyl="$HOME/venvs/transgi/bin/python"
bmw="$HOME/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml"
bcam="$HOME/rest_stab118c/bmw/scene_v2/export_bmw118b.json"
lr3="$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml"
lcam="$base/repo/experiments/ecro_high118e/protocol/lr3_development_views.json"
fixture="$base/repo/experiments/ecro_nearmirror93e/scene.json"
tier="${1:-0}"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$base/status.tmp"; mv "$base/status.tmp" "$base/status"; }
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$logs/gpu.csv" &
monitor=$!
pids=()
cleanup() {
    rc=$?
    if [ "$rc" != 0 ]; then state "FAILED tier=$tier rc=$rc"; fi
    kill "$monitor" 2>/dev/null || true
}
trap cleanup EXIT
trap 'for id in "${pids[@]}"; do kill "$id" 2>/dev/null || true; done; exit 143' TERM INT
if [ "$tier" = 0 ]; then
    "$py" -B "$src/retained118f.py" aggregate "$HOME/rest_learn118d/results/stageA/gen/frames/oracle" "$out/retained_d" > "$logs/aggregation.log" 2>&1 &
    pids+=("$!")
    "$py" -B "$src/retained118f.py" bmw "$old/bmw" "$out/retained_bmw" --xml "$bmw" > "$logs/occupancy_bmw.log" 2>&1 &
    pids+=("$!")
    "$pyl" -B "$src/retained118f.py" lr3 "$old/lr3" "$out/retained_lr3" --xml "$lr3" > "$logs/occupancy_lr3.log" 2>&1 &
    pids+=("$!")
fi
"$py" -B "$src/diagnose118f.py" bmw "$bmw" "$bcam" "$out/bmw" --tier "$tier" > "$logs/tier${tier}_bmw.log" 2>&1 &
pids+=("$!")
"$pyl" -B "$src/diagnose118f.py" lr3 "$lr3" "$lcam" "$out/lr3" --tier "$tier" > "$logs/tier${tier}_lr3.log" 2>&1 &
pids+=("$!")
"$py" -B "$src/diagnose118f.py" sharp "$fixture" "$fixture" "$out/sharp" --tier "$tier" > "$logs/tier${tier}_sharp.log" 2>&1 &
pids+=("$!")
state "RUNNING tier=$tier launcher=$$ workers=${pids[*]}"
rc=0
for id in "${pids[@]}"; do wait "$id" || rc=$?; done
if [ "$rc" != 0 ]; then exit "$rc"; fi
state "COMPLETE tier=$tier"
