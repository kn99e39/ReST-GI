#!/usr/bin/env bash
# WL132 training chain on LabServer69 (RTX 3090 24 GB; WL132 Amendment 2, protocol/amendment2_132.json).
# Run from the staged copy ~/rest_int132/repo (not a git work tree: COMMIT file = source commit). Launched detached by
# xfer132.sh after the data transfer and sha256 verification. Scientific settings = protocol int132_v1 stages.C/D.training;
# only placement, memory caps and scheduling differ (Amendment 2):
#   LR3 h2 probe s13201 (--stop-at 3000; alone on the GPU, no memory cap: needs ~22 GB)
#   -> group: D01 D3 / D3S x seeds 13211 / 13212 (24,000 steps, --mem-gb 4) and LR3 scalar probe s13201 (--stop-at 3000, no cap)
#        -> probe gate -> if PROCEED: LR3 scalar s13201 resume to 24,000, then scalar s13202 (inside the group)
#   -> if PROCEED: LR3 h2 s13201 resume to 24,000, then LR3 h2 s13202 (each alone)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/nd/NeuralShaderDemo/external/relightable-neural-assets/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
P=results/int132/primary
OUT="$REPO/$P"
mkdir -p "$OUT/logs69" "$OUT/train"
ST="$OUT/chain69.status"; LOG="$OUT/chain69.log"; REC="$OUT/steps69.tsv"
cd "$REPO"
echo "RUNNING start $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN WL132 LabServer69 training chain (pid $$, source commit $(cat COMMIT 2>/dev/null))" >> "$LOG"
[ -f "$REC" ] || printf 'label\trc\tstart\tend\n' > "$REC"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 >> "$OUT/gpu69_5s.csv" 2>/dev/null &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT
run() {
  local label="$1"; shift
  local lf="$OUT/logs69/$label.log" t0; t0=$(date -Is)
  echo "$t0 BEGIN $label: $*" >> "$LOG"
  "$PY" -B "$@" >> "$lf" 2>&1
  local rc=$?
  echo "$(date -Is) END rc=$rc $label" >> "$LOG"
  { grep -E "Traceback|Error" "$lf" | tail -3 >> "$LOG"; } || true
  printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$t0" "$(date -Is)" >> "$REC"
  return $rc
}
train() {   # exit 0 = completed, 3 = TEST_STOP at --stop-at
  run "$@"; local rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then echo "$(date -Is) TRAIN_FAILED $1 rc=$rc" >> "$LOG"; return 1; fi
  return 0
}
LR3COMMON=(--data results/ecro_lr3_114a/primary/data --relation results/int132/relation132_lr3.pt --sidecar-root $P/lr3_sidecar --depth F --recipe VDEN --steps 24000 --val-every 1000 --ckpt-every 1000 --stop-dead 1000)
D01COMMON=(--data $P/d01_data --relation per-item --depth F --recipe VDEN --steps 24000 --val-every 1000 --ckpt-every 1000 --stop-dead 1000 --mem-gb 4)

echo "RUNNING C_probe_h2 $(date -Is)" > "$ST"
train C_h2_s13201_probe experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13201 --stop-at 3000 --out $P/train/lr3_h2_s13201

echo "RUNNING group_D01_C3s $(date -Is)" > "$ST"
PIDS=()
for arm in h2 scalar; do
  for s in 13211 13212; do
    name=D3; [ $arm = scalar ] && name=D3S
    train "D_${name}_s$s" experiments/ecro_int132/train132.py train "${D01COMMON[@]}" --arm $arm --seed $s --out $P/train/d01_${arm}_s$s &
    PIDS+=($!)
    sleep 20
  done
done
(
  train C_scalar_s13201_probe experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13201 --stop-at 3000 --out $P/train/lr3_scalar_s13201
  run C_probe_gate experiments/ecro_int132/gate132_probe.py --h2 $P/train/lr3_h2_s13201 --scalar $P/train/lr3_scalar_s13201 --out $P/train/probe_gate.json
  if [ $? -eq 0 ]; then
    train C_scalar_s13201 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13201 --out $P/train/lr3_scalar_s13201
    train C_scalar_s13202 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13202 --out $P/train/lr3_scalar_s13202
  else
    echo "$(date -Is) GATE: probe did not qualify; LR3 full runs are not started" >> "$LOG"
  fi
) &
PIDS+=($!)
for p in "${PIDS[@]}"; do wait "$p" || true; done
echo "$(date -Is) group done" >> "$LOG"

if [ "$("$PY" -c "import json;print(json.load(open('$P/train/probe_gate.json')).get('decision'))" 2>/dev/null || true)" = PROCEED ]; then
  echo "RUNNING C_h2_full $(date -Is)" > "$ST"
  train C_h2_s13201 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13201 --out $P/train/lr3_h2_s13201
  train C_h2_s13202 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13202 --out $P/train/lr3_h2_s13202
fi
echo "DONE $(date -Is)" > "$ST"
echo "$(date -Is) END WL132 LabServer69 training chain" >> "$LOG"
