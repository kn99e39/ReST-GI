#!/usr/bin/env bash
# WL132 local chain part 2 (after the owner moved training to LabServer69, 2026-12-14; WL132 Amendment 2).
# The phase-1 chain (chain132.sh) was stopped during B_xri_selftest; this runs, on the local 5080, the remaining Stage B steps
# and the data generation (Mitsuba 3.9.1 / 3.5.1 stacks exist only here), then stops. Training runs on LabServer69 afterwards.
#   wait for the orphaned xri_132 selftest -> B_edit_selftest -> B_train_st_new -> B_train_st_legacy
#   -> B_lr3_selftest_abs (disclosed re-run of the lr3_132 selftest with an absolute --out: the first run's stage-P record was
#      written under experiments/ecro_int132/results/... because of a relative-path defect, see COPY_NOTE)
#   -> LR3 sidecars train 0:128 / val 0:16 (m 4) -> D01 gen train 0:128 / val 0:16
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
NEWPY=/c/Users/dna10/rest_rt117_venv/Scripts/python.exe
LEGPY="$REPO/external/8dna26/.venv-cu128/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 D01_LOOP_RECORD=0
P=results/int132/primary
OUT="$REPO/$P"
ST="$OUT/chain.status"; LOG="$OUT/chain.log"; REC="$OUT/steps.tsv"
cd "$REPO"
echo "RUNNING local2 $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN chain132_local2 (pid $$, commit $(git rev-parse HEAD 2>/dev/null))" >> "$LOG"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 >> "$OUT/gpu_5s.csv" 2>/dev/null &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT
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
hard() { run "$@" || { echo "FAILED $1 $(date -Is)" > "$ST"; echo "$(date -Is) STOP: $1 failed" >> "$LOG"; exit 1; }; }

# the orphaned B_xri_selftest of the stopped chain finished before this run (checked by the orchestrator; its JSON / log are complete)
echo "$(date -Is) relaunch: orphaned B_xri_selftest had finished (results/int132/primary/stageB/xri_132_selftest.json); first local2 launch stuck in a self-matching wait loop and was stopped" >> "$LOG"

run B_edit_selftest   new    experiments/ecro_int132/lr3_edit132.py --selftest --out $P/stageB/lr3_edit132_selftest.json || true
run B_train_st_new    new    experiments/ecro_int132/train132.py --selftest --selftest-parts identity,relation,resume,real,peritem || true
run B_train_st_legacy legacy experiments/ecro_int132/train132.py --selftest --selftest-parts identity,relation,resume,peritem || true
run B_lr3_selftest_abs new   experiments/ecro_int132/lr3_132.py --selftest --out "$OUT/stageB/lr3_132_selftest_abs.json" || true

hard C_sidecar_train new experiments/ecro_int132/lr3_132.py --write-sidecars train:0:128 --m 4 --sidecar-root $P/lr3_sidecar
hard C_sidecar_val   new experiments/ecro_int132/lr3_132.py --write-sidecars val:0:16 --m 4 --sidecar-root $P/lr3_sidecar
hard D_gen_train legacy experiments/ecro_int132/d01_132.py gen --root $P/d01_data --split train --items 0:128 --spp 64 --halves 1 --side-spp 16
hard D_gen_val   legacy experiments/ecro_int132/d01_132.py gen --root $P/d01_data --split val --items 0:16 --spp 128 --halves 2 --side-spp 16
echo "LOCAL2_DONE $(date -Is)" > "$ST"
echo "$(date -Is) END chain132_local2" >> "$LOG"
