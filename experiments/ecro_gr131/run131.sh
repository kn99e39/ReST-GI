#!/usr/bin/env bash
# WL131 detached runner on LabServer69: run131.sh NAME SCRIPT [ARGS...] -> logs/NAME.log, logs/NAME.status
set -Eeuo pipefail
w="$HOME/rest_gr131"; src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # Amendment 1: the deployment this runner lives in
name=$1; shift
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
unset WL102_AREA_FLOOR WL114A_DEV WL118B_ORIG_LOOP
py="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
cd "$src"
echo "RUNNING $$ $(date -u +%FT%TZ)" > "$w/logs/$name.status"
if PYTHONDONTWRITEBYTECODE=1 "$py" -B "$@" > "$w/logs/$name.log" 2>&1; then echo "DONE $(date -u +%FT%TZ)" > "$w/logs/$name.status"
else rc=$?; echo "FAILED $rc $(date -u +%FT%TZ)" > "$w/logs/$name.status"; fi
