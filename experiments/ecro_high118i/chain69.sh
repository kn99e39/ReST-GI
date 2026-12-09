#!/usr/bin/env bash
set -euo pipefail
b="$HOME/rest_high118i"
src="$b/repo/experiments/ecro_high118i"
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
phase="${1:-capacity}"
mkdir -p "$b/results" "$b/logs"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
state() {
    printf '%s %s phase=%s\n' "$(date -u +%FT%TZ)" "$1" "$phase" > "$b/status_chain.tmp"
    mv "$b/status_chain.tmp" "$b/status_chain"
}
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$b/logs/gpu.csv" &
monitor=$!
finish() {
    rc=$?
    if [[ "$rc" != 0 ]]; then state "FAILED:$rc"; fi
    kill "$monitor" 2>/dev/null || true
}
trap finish EXIT
state "RUNNING:$$"
if [[ ! -s "$b/results/stage_a.json" ]]; then
    "$py" -B "$src/retained118i.py" "$b/results" > "$b/logs/stage_a.log" 2>&1
fi
if [[ "$phase" == capacity ]]; then state COMPLETE_STAGE_A; exit 0; fi
if [[ "$phase" != basis && "$phase" != bank ]]; then exit 2; fi
"$py" -B "$src/basis118i.py" "$b/results" > "$b/logs/layout.log" 2>&1
workers=()
for replica in 0 1 2 3; do
    (
        set -e
        for source in 0 1; do
            "$py" -B "$src/basis118i.py" "$b/results" --source "$source" --replica "$replica"
        done
    ) > "$b/logs/basis_$replica.log" 2>&1 &
    workers+=("$!")
done
rc=0
for pid in "${workers[@]}"; do wait "$pid" || rc=$?; done
if [[ "$rc" != 0 ]]; then exit "$rc"; fi
if [[ "$phase" == bank ]]; then state COMPLETE_BANK; exit 0; fi
if [[ ! -s "$b/results/basis_analysis.json" ]]; then
    if [[ ! -s "$b/results/basis_pilot.json" ]]; then
        "$py" -B "$src/evaluate118i.py" "$b/results" > "$b/logs/analysis_pilot.log" 2>&1
    fi
    if [[ -s "$b/results/basis_pilot.json" ]]; then
        targets=$("$py" -B -c 'import json,sys; print(*[f"{k}:{v}" for k,v in json.load(open(sys.argv[1]))["extension_requested"].items()])' "$b/results/basis_pilot.json")
        for item in $targets; do
            workers=()
            for replica in 0 1 2 3; do
                "$py" -B "$src/basis118i.py" "$b/results" --source "${item%:*}" --target "${item#*:}" --replica "$replica" \
                    > "$b/logs/extend_${item%:*}_$replica.log" 2>&1 &
                workers+=("$!")
            done
            for p in "${workers[@]}"; do wait "$p" || rc=$?; done
            if [[ "$rc" != 0 ]]; then exit "$rc"; fi
        done
        "$py" -B "$src/evaluate118i.py" "$b/results" --extended > "$b/logs/analysis_final.log" 2>&1
    fi
fi
if [[ ! -s "$b/results/contract.json" ]]; then
    "$py" -B "$src/contract118i.py" "$b/results" > "$b/results/contract.tmp" 2> "$b/logs/contract.log"
    mv "$b/results/contract.tmp" "$b/results/contract.json"
fi
state COMPLETE_STAGE_B
