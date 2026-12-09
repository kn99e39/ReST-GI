#!/usr/bin/env bash
# WL118J detached chain on LabServer69. Usage: chain118j.sh <stage> [B] [launches]
#   probe : validate (V1/V2), then a 2-launch timing probe per arm
#   main  : measure every arm with the given B / launches, then a 4x longer independent nee run
set -E -o pipefail
STAGE=$1; B=${2:-65536}; NL=${3:-2}
W="$HOME/rest_mis118j"; R="$W/results/$STAGE"; mkdir -p "$R"
PY="$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python"
export PYTHONUNBUFFERED=1 RT117_MI_DIR="$HOME/rest_dyn101/external/mi_3.8.0"
export LD_LIBRARY_PATH="$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=4
log() { echo "$(date -u +%FT%TZ) $*" >> "$R/chain.log"; }
trap 'log FAILED line $LINENO; touch "$R/FAILED"' ERR
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 >> "$R/gpu.csv" 2>&1 &
MON=$!
log "start $STAGE B=$B launches=$NL"
if [ "$STAGE" = probe ]; then
  "$PY" "$W/mis118j.py" validate --out "$R/validate.json" > "$R/validate.log" 2>&1
  log "validate passed"
fi
if [ "$STAGE" = ext ]; then   # post hoc extension (labelled): independent streams nee ext 2, bal ext 1, pooled with main
  "$PY" "$W/mis118j.py" measure --arm nee --ext 2 --B "$B" --launches "$NL" --out "$R/heavy_nee.npz" > "$R/heavy_nee.log" 2>&1
  log "ext nee done"
  "$PY" "$W/mis118j.py" measure --arm bal --ext 1 --B "$B" --launches "$NL" --out "$R/m_bal.npz" > "$R/m_bal.log" 2>&1
  log "ext bal done"; kill $MON; log DONE; touch "$R/DONE"; exit 0
fi
for arm in nee bal pow bsdf; do
  "$PY" "$W/mis118j.py" measure --arm $arm --B "$B" --launches "$NL" --out "$R/m_$arm.npz" > "$R/m_$arm.log" 2>&1
  log "arm $arm done"
done
if [ "$STAGE" = main ]; then   # independent large NEE-only run: expectation check of the production estimator
  "$PY" "$W/mis118j.py" measure --arm nee --ext 1 --B "$B" --launches $((NL * 4)) --out "$R/heavy_nee.npz" > "$R/heavy_nee.log" 2>&1
  log "heavy nee done"
fi
kill $MON
log DONE; touch "$R/DONE"
