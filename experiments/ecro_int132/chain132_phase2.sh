#!/usr/bin/env bash
# WL132 phase 2 (local RTX 5080, Git Bash, detached via launch132.ps1 -Script experiments/ecro_int132/chain132_phase2.sh).
# Protocol int132_v1 execution.evaluation_code: Stage C-E evaluation, Stage G and the verdict run here, after the LabServer69
# training chain (Amendment 2) has written DONE. Nothing here trains; no frozen file is written.
#   0. wait for LabServer69 chain69.status = DONE (poll every 10 min; ssh failures tolerated)
#   1. copy back the training tree + 69 chain records, sha256-verified (manifest written on 69, checked here)
#   2. same-stack references (lr3_edit132 ref, 65,536 spp, seeds 11 12): T0 scene (= C0), T1 scene, T0 point
#   3. eval132_lr3, c4_dense132, eval132_lr3_edit, eval132_xri (new stack); eval132_d01 --e-fine (legacy stack)
#   4. xri_132 --raw-overhead, then stageG132 --part all (exclusive GPU: run last, nothing else on the GPU)
#   5. verdict132
# Status results/int132/primary/phase2.status, log phase2.log, step rows phase2_steps.tsv, GPU log gpu_phase2_5s.csv.
set -uo pipefail
R=C:/Projects/ReST-GI
cd "$R" || exit 2
P=results/int132/primary
E=$P/eval
H=LabServer69
RR=rest_int132/repo
NEWPY=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe
OLDPY=$R/external/8dna26/.venv-cu128/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
ST=$P/phase2.status; LOG=$P/phase2.log; REC=$P/phase2_steps.tsv
mkdir -p $E/refs $E/logs
[ -f "$REC" ] || printf 'label\trc\tstart\tend\n' > "$REC"
log() { echo "$(date -Is) $*" >> "$LOG"; }
step() {   # step LABEL PY ARGS...  (one python process per step, log in eval/logs)
  local label="$1" py="$2"; shift 2
  local t0; t0=$(date -Is)
  echo "RUNNING $label $t0" > "$ST"; log "BEGIN $label: $*"
  "$py" -B "$@" > "$E/logs/$label.log" 2>&1
  local rc=$?
  log "END rc=$rc $label"; { grep -E "Traceback|Error" "$E/logs/$label.log" | tail -3 >> "$LOG"; } || true
  printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$t0" "$(date -Is)" >> "$REC"
  return $rc
}
log "BEGIN phase 2 (pid $$, HEAD $(git rev-parse HEAD))"

# ---- 0. wait for the LabServer69 training chain
echo "WAITING_69 $(date -Is)" > "$ST"
while :; do
  s=$(ssh -o ConnectTimeout=20 -o BatchMode=yes $H "cat ~/$RR/$P/chain69.status" 2>/dev/null || true)
  case "$s" in DONE*) log "69 chain: $s"; break ;; esac
  sleep 600
done

# ---- 1. copy back (manifest on 69, verify here)
echo "COPYBACK $(date -Is)" > "$ST"
ssh $H "cd ~/$RR && find $P/train $P/logs69 -type f -print0 | xargs -0 sha256sum > $P/copyback_manifest.sha256 && sha256sum $P/chain69.status $P/chain69.log $P/steps69.tsv $P/gpu69_5s.csv >> $P/copyback_manifest.sha256" >> "$LOG" 2>&1
ok=0
for try in 1 2; do
  if ssh $H "cd ~/$RR && tar cf - $P/train $P/logs69 $P/chain69.status $P/chain69.log $P/chain69.out $P/steps69.tsv $P/gpu69_5s.csv $P/copyback_manifest.sha256" | tar xf -; then
    if sha256sum -c --quiet $P/copyback_manifest.sha256 > $P/copyback_verify.log 2>&1; then ok=1; break; fi
  fi
  log "copy-back attempt $try failed"; tail -5 $P/copyback_verify.log >> "$LOG" 2>/dev/null
done
if [ $ok -ne 1 ]; then echo "FAILED copyback $(date -Is)" > "$ST"; log "FAILED copy-back verification"; exit 1; fi
log "copy-back verified ($(wc -l < $P/copyback_manifest.sha256) files)"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 >> $P/gpu_phase2_5s.csv 2>/dev/null &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT

# ---- 2. same-stack references
for spec in "T0 scene ref_T0_scene" "T1 scene ref_T1_scene" "T0 point ref_T0_point"; do
  set -- $spec
  step "ref_$1_$2" "$NEWPY" experiments/ecro_int132/lr3_edit132.py ref --pose $1 --light $2 --spp 65536 --seeds 11 12 --out $E/refs/$3
done
C0=$E/refs/ref_T0_scene.npz

# ---- 3. evaluation modules (a failed module is recorded; the next one still runs; the verdict marks missing inputs)
step eval_lr3 "$NEWPY" experiments/ecro_int132/eval132_lr3.py --out $E/lr3 --c0 $C0
step eval_c4 "$NEWPY" experiments/ecro_int132/c4_dense132.py --out $E/c4
step eval_lr3edit "$NEWPY" experiments/ecro_int132/eval132_lr3_edit.py --out $E/lr3edit --ref-t0 $C0 --ref-t1 $E/refs/ref_T1_scene.npz --ref-point $E/refs/ref_T0_point.npz
step eval_xri "$NEWPY" experiments/ecro_int132/eval132_xri.py --out $E/xri --c0 $C0
D01_LOOP_RECORD=0 step eval_d01 "$OLDPY" experiments/ecro_int132/eval132_d01.py --out $E/d01 --e-fine

# ---- 4. resources (exclusive GPU; the GPU logger is stopped so that it is not a concurrent process)
kill $GPULOG 2>/dev/null; trap - EXIT
step raw_overhead "$NEWPY" experiments/ecro_int132/xri_132.py --raw-overhead --raw-out $E/res/xri_132_rawqc_lr3.json
step stageG "$NEWPY" experiments/ecro_int132/stageG132.py --part all --out $E/res

# ---- 5. verdict
step verdict "$NEWPY" experiments/ecro_int132/verdict132.py --out $P/verdict132.json
echo "PHASE2_DONE $(date -Is)" > "$ST"
log "PHASE2_DONE"
