#!/usr/bin/env bash
# WL132 primary chain, phase 1 (protocol int132_v1, experiments/ecro_int132/protocol/protocol132.json). Local RTX 5080 only.
# Launched detached (Win32_Process via launch132.ps1), so it survives the Claude session. Order:
#   Stage B (each check recorded; a failure does not stop the chain - training does not depend on Stage B)
#   -> LR3 sidecars (train 0:128, val 0:16; m 4) -> D01 data (train 0:128, val 0:16)
#   -> LR3 h2 probe s13201 (--stop-at 3000; alone on the GPU)
#   -> concurrent group: D01 D3 / D3S x seeds 13211 / 13212 (24,000 steps) and LR3 scalar probe s13201 (--stop-at 3000)
#        -> probe gate (gate132_probe.py) -> if PROCEED: LR3 scalar s13201 resume to 24,000, then scalar s13202 (inside the group)
#   -> if PROCEED: LR3 h2 s13201 resume to 24,000 (alone), then LR3 h2 s13202 (alone)
#   -> chain132_phase2.sh if it exists (evaluation; committed before it runs)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
NEWPY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
LEGPY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 D01_LOOP_RECORD=0
unset WL132_DEV 2>/dev/null || true
P=results/int132/primary
OUT="$REPO/$P"
mkdir -p "$OUT/logs" "$OUT/stageB" "$OUT/train"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"; REC="$OUT/steps.tsv"
cd "$REPO"
echo "RUNNING start $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN WL132 phase 1 (pid $$, commit $(git rev-parse HEAD 2>/dev/null))" >> "$LOG"
[ -f "$REC" ] || printf 'label\trc\tstart\tend\n' > "$REC"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 >> "$OUT/gpu_5s.csv" 2>/dev/null &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT

# run LABEL STACK ARGS... : one python process; returns its exit code; recorded in steps.tsv and chain.log
run() {
  local label="$1" stack="$2"; shift 2
  local py="$NEWPY"; [ "$stack" = legacy ] && py="$LEGPY"
  local lf="$OUT/logs/$label.log" t0; t0=$(date -Is)
  echo "$t0 BEGIN $label ($stack): $*" >> "$LOG"
  "$py" -B "$@" >> "$lf" 2>&1
  local rc=$?
  echo "$(date -Is) END rc=$rc $label" >> "$LOG"
  { grep -E "Traceback|Error" "$lf" | grep -v jit_shutdown | tail -3 >> "$LOG"; } || true
  printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$t0" "$(date -Is)" >> "$REC"
  return $rc
}
hard() {  # hard LABEL STACK ARGS... : stop the chain on a nonzero exit
  run "$@" || { echo "FAILED $1 $(date -Is)" > "$ST"; echo "$(date -Is) STOP: $1 failed" >> "$LOG"; exit 1; }
}
# training: exit 0 = completed, 3 = TEST_STOP at --stop-at; anything else is a failure of that run (recorded, the chain goes on)
train() {  # train LABEL STACK ARGS...
  run "$@"; local rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then echo "$(date -Is) TRAIN_FAILED $1 rc=$rc" >> "$LOG"; return 1; fi
  return 0
}

LR3DATA=results/ecro_lr3_114a/primary/data
REL=results/int132/relation132_lr3.pt
SIDE=$P/lr3_sidecar
D01DATA=$P/d01_data
LR3COMMON=(--data $LR3DATA --relation $REL --sidecar-root $SIDE --depth F --recipe VDEN --steps 24000 --val-every 1000 --ckpt-every 1000 --stop-dead 1000 --mem-gb 12)
D01COMMON=(--data $D01DATA --relation per-item --depth F --recipe VDEN --steps 24000 --val-every 1000 --ckpt-every 1000 --stop-dead 1000 --mem-gb 4)

# ---------------- Stage B (recorded, soft) ----------------
echo "RUNNING stageB $(date -Is)" > "$ST"
run B_tests132        legacy experiments/ecro_int132/tests132.py || true
run B_regress132      new    experiments/ecro_int132/regress132.py --run stageB || true
run B_b4_rt101        new    experiments/ecro_int132/b4_rt101_132.py --out $P/stageB/b4 || true
run B_xri_groupAB     new    experiments/ecro_int132/xri_132.py --stageB-groupAB --out $P/stageB/xri_groupAB || true
run B_lr3_selftest    new    experiments/ecro_int132/lr3_132.py --selftest --out $P/stageB/lr3_132_selftest.json || true
run B_d01_selftest    legacy experiments/ecro_int132/d01_132.py --selftest --out $P/stageB/d01_132_selftest.json || true
run B_opt_selftest    legacy experiments/ecro_int132/optical_132.py --selftest --out $P/stageB/optical_132_selftest.json || true
run B_xri_selftest    new    experiments/ecro_int132/xri_132.py --selftest --out $P/stageB/xri_132_selftest.json || true
run B_edit_selftest   new    experiments/ecro_int132/lr3_edit132.py --selftest --out $P/stageB/lr3_edit132_selftest.json || true
run B_train_st_new    new    experiments/ecro_int132/train132.py --selftest --selftest-parts identity,relation,resume,real,peritem || true
run B_train_st_legacy legacy experiments/ecro_int132/train132.py --selftest --selftest-parts identity,relation,resume,peritem || true

# ---------------- data ----------------
echo "RUNNING data $(date -Is)" > "$ST"
hard C_sidecar_train new experiments/ecro_int132/lr3_132.py --write-sidecars train:0:128 --m 4 --sidecar-root $SIDE
hard C_sidecar_val   new experiments/ecro_int132/lr3_132.py --write-sidecars val:0:16 --m 4 --sidecar-root $SIDE
hard D_gen_train legacy experiments/ecro_int132/d01_132.py gen --root $D01DATA --split train --items 0:128 --spp 64 --halves 1 --side-spp 16
hard D_gen_val   legacy experiments/ecro_int132/d01_132.py gen --root $D01DATA --split val --items 0:16 --spp 128 --halves 2 --side-spp 16

# ---------------- LR3 h2 probe (alone) ----------------
echo "RUNNING C_probe_h2 $(date -Is)" > "$ST"
train C_h2_s13201_probe new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13201 --stop-at 3000 --out $P/train/lr3_h2_s13201

# ---------------- concurrent group: D01 training + LR3 scalar probe -> gate -> LR3 scalar full ----------------
echo "RUNNING group_D01_C3s $(date -Is)" > "$ST"
PIDS=()
for arm in h2 scalar; do
  for s in 13211 13212; do
    name=D3; [ $arm = scalar ] && name=D3S
    train "D_${name}_s$s" legacy experiments/ecro_int132/train132.py train "${D01COMMON[@]}" --arm $arm --seed $s --out $P/train/d01_${arm}_s$s &
    PIDS+=($!)
    sleep 20
  done
done
(
  train C_scalar_s13201_probe new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13201 --stop-at 3000 --out $P/train/lr3_scalar_s13201
  run C_probe_gate new experiments/ecro_int132/gate132_probe.py --h2 $P/train/lr3_h2_s13201 --scalar $P/train/lr3_scalar_s13201 --out $P/train/probe_gate.json
  if [ $? -eq 0 ]; then
    train C_scalar_s13201 new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13201 --out $P/train/lr3_scalar_s13201
    train C_scalar_s13202 new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13202 --out $P/train/lr3_scalar_s13202
  else
    echo "$(date -Is) GATE: probe did not qualify; LR3 full runs are not started" >> "$LOG"
  fi
) &
PIDS+=($!)
for p in "${PIDS[@]}"; do wait "$p" || true; done
echo "$(date -Is) group done" >> "$LOG"

# ---------------- LR3 h2 full runs (alone) ----------------
if [ "$("$NEWPY" -c "import json;print(json.load(open('$P/train/probe_gate.json')).get('decision'))" 2>/dev/null || true)" = PROCEED ]; then
  echo "RUNNING C_h2_full $(date -Is)" > "$ST"
  train C_h2_s13201 new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13201 --out $P/train/lr3_h2_s13201
  train C_h2_s13202 new experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13202 --out $P/train/lr3_h2_s13202
fi

# ---------------- phase 2 (evaluation), if committed ----------------
if [ -f "$HERE/chain132_phase2.sh" ]; then
  echo "RUNNING phase2 $(date -Is)" > "$ST"
  echo "$(date -Is) BEGIN phase2 (commit $(git rev-parse HEAD 2>/dev/null))" >> "$LOG"
  bash "$HERE/chain132_phase2.sh" >> "$OUT/logs/phase2.log" 2>&1
  rc=$?
  echo "$(date -Is) END phase2 rc=$rc" >> "$LOG"
  if [ $rc -ne 0 ]; then echo "FAILED phase2 $(date -Is)" > "$ST"; exit 1; fi
  echo "DONE phase2 $(date -Is)" > "$ST"
else
  echo "PHASE1_DONE $(date -Is) (no chain132_phase2.sh)" > "$ST"
fi
echo "$(date -Is) END WL132 chain" >> "$LOG"
