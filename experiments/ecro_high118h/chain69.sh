#!/usr/bin/env bash
set -euo pipefail
b="$HOME/rest_high118h"
source_dir="$b/repo/experiments/ecro_high118h"
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
state() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > "$b/status_chain.tmp"
    mv "$b/status_chain.tmp" "$b/status_chain"
}
trap 'code=$?; if [[ "$code" != 0 ]]; then state "FAILED:$code"; fi' EXIT
mkdir -p "$b/logs"
state "RUNNING:$$"
await_stage() {
    local stage="$1"
    for ((seconds=0; seconds<21600; seconds+=10)); do
        if [[ -f "$b/status_$stage" ]]; then
            if grep -q COMPLETE "$b/status_$stage"; then return; fi
            if grep -q FAILED "$b/status_$stage"; then cat "$b/status_$stage"; return 1; fi
        fi
        sleep 10
    done
    return 1
}
await_stage prepare
await_stage point
"$py" -B "$source_dir/analyze118h.py" "$b/results" --server --point-only
deficient() {
    "$py" -B -c 'import json,sys; print(*json.load(open(sys.argv[1]))["point_deficient"])' "$b/results/point_analysis.json"
}
layouts=$(deficient)
if [[ -n "$layouts" ]]; then
    for layout in $layouts; do
        bash "$source_dir/run69.sh" point "$layout" 1
    done
    "$py" -B "$source_dir/analyze118h.py" "$b/results" --server --point-only
fi
await_stage native
await_stage audit
"$py" -B "$source_dir/analyze118h.py" "$b/results" --server
if [[ ! -s "$b/results/contract.json" ]]; then
    "$py" -B "$source_dir/contract118h.py" "$b/results/point" > "$b/results/contract.tmp" 2> "$b/logs/contract.log"
    mv "$b/results/contract.tmp" "$b/results/contract.json"
fi
state COMPLETE_STAGE_A
