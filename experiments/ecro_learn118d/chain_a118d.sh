#!/bin/bash
# WL118D Stage A chain (LabServer69; detached with setsid; resumable: finished outputs are skipped). Protocol: protocol/stageA_118d.json.
#   A0 authentication -> three GPU queues in parallel:
#     genB: A3 HP / EVAL targets (BMW27) -> A1 replicas (BMW27) -> A2 frames
#     genL: A3 HP / EVAL targets (LR3) -> A1 replicas (LR3)
#     train: A3 ord arms (both scenes) -> hp arms when their targets exist
#   -> A1 statistics (CPU pool, as soon as replicas exist) -> sets -> evaluation of every checkpoint -> A2 statistics -> A3 rules
#   -> conditional A3x (9,000 steps) -> STAGEA_DONE.  Any error writes FAILED.
set -E -o pipefail
B=$HOME/rest_learn118d; C=$B/repo/experiments/ecro_learn118d; S=$B/repo/experiments/ecro_stab118c; R=$B/results/stageA
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python        # trainer + env117 (Mitsuba 3.8.0) for BMW27 targets / frames
PYT=$HOME/venvs/transgi/bin/python                                  # Mitsuba 3.6.4 for LR3 targets (the stored LR3 data's stack)
DB=$HOME/rest_stab118c/bmw/primary/data; DL=$HOME/rest_wl114b/data_lr3/data
BXML=$HOME/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml; BEXP=$HOME/rest_stab118c/bmw/scene_v2/export_bmw118b.json
LXML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
AMD=$HOME/rest_stab118c/results/stageCD/amd1/bmw_frames; RC=$HOME/rest_stab118c/results/stageCD
mkdir -p $R/logs $R/runs $R/eval $R/gen $R/sets
rm -f $R/FAILED                                                     # a relaunch resumes; a stale FAILED would stop the waiters
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}
unset WL114A_DEV WL118B_ORIG_LOOP
log() { echo "$(date -u +%FT%TZ) $*" >> $R/logs/chain.log; }
fail() { log "FAILED $*"; touch $R/FAILED; kill 0; exit 1; }
trap 'fail "line $LINENO rc=$?"' ERR
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $R/logs/gpu.log 2>&1 &
GL=$!
trap 'kill $GL 2>/dev/null' EXIT
log "stageA start commit $(cat $B/repo/COMMIT)"

# ---------------- A0 authentication ----------------
[ -f $R/auth_bmw.json ] || $PY -B $C/rep118d.py auth bmw $BXML $DB $R/auth_bmw.json > $R/logs/auth_bmw.log 2>&1
[ -f $R/auth_lr3.json ] || $PYT -B $C/rep118d.py auth lr3 $LXML $DL $R/auth_lr3.json > $R/logs/auth_lr3.log 2>&1
$PY - $R $RC $AMD $DL <<'EOF' > $R/logs/auth_check.log 2>&1
import hashlib, json, sys
from pathlib import Path
R, RC, AMD, DL = (Path(x) for x in sys.argv[1:])
out = {}
for s in ('bmw', 'lr3'):
    a = json.loads((R / f'auth_{s}.json').read_text())
    ok = a['source_equal'] and a['repeat_call_bitwise_equal'] and all(a[c]['rel_l1_regen_vs_stored_half0'] <= 1e-3 for c in ('f2', 'fhF'))
    out[f'generator_{s}'] = ok
    assert ok, f'generator authentication failed for {s}'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for d in sorted(RC.glob('*_s102*')):
    r = json.loads((d / 'result.json').read_text())
    assert sha(d / 'model.pt') == r['checkpoint_sha256'], f'checkpoint hash mismatch {d.name}'
    out[f'ckpt_{d.name}'] = r['checkpoint_sha256']
for f in sorted(AMD.glob('reference_cam*_h*.npz')) + [AMD / 'oracle_table.npz']:
    out[f'amd1_{f.name}'] = sha(f)
for f in [DL / 'geometry.npz'] + [DL / 'train' / f'g{i:03d}.npz' for i in range(12)] + [DL / 'val' / f'g{i:03d}.npz' for i in range(4)]:
    out[f'lr3_{f.parent.name}_{f.name}'] = sha(f)
(R / 'auth_hashes.json').write_text(json.dumps(out, indent=1))
print('AUTH_OK')
EOF
[ -f $R/bmw_data_sha256_server.txt ] || $PY -B $S/hash118c.py $HOME/rest_stab118c/bmw primary/data $R/bmw_data_sha256_server.txt 14 > $R/logs/hash.log 2>&1
diff -q $R/bmw_data_sha256_server.txt $S/protocol/bmw_data_sha256.txt > /dev/null || fail "BMW27 data manifest mismatch"
log "A0 authentication passed (generators, checkpoints, BMW27 manifest)"

# ---------------- queues ----------------
genB() {
  $PY -B $C/rep118d.py items bmw $BXML $DB $R/gen/hp_bmw 0:12 hp 1024 > $R/logs/hp_bmw.log 2>&1 || return 1; touch $R/HP_BMW_DONE; log "HP bmw done"
  $PY -B $C/rep118d.py items bmw $BXML $DB $R/gen/ev_bmw 0:12 eval 512 > $R/logs/ev_bmw.log 2>&1 || return 1; log "EVAL bmw done"
  $PY -B $C/rep118d.py reps bmw $BXML $DB $R/gen/reps_bmw 0:4 64 64 0:1 128 > $R/logs/reps_bmw.log 2>&1 || return 1; touch $R/A1_BMW_DONE; log "A1 replicas bmw done"
  $PY -B $C/frames118d.py $BXML $BEXP $DB $AMD $R/gen/frames 8192 8 256 64 2048 4 > $R/logs/frames.log 2>&1 || return 1   # + 8 group readouts
  grep -q FRAMES118D_COMPLETE $R/logs/frames.log || return 1; log "A2 frames done"
}
genL() {
  $PYT -B $C/rep118d.py items lr3 $LXML $DL $R/gen/hp_lr3 0:12 hp 1024 > $R/logs/hp_lr3.log 2>&1 || return 1; touch $R/HP_LR3_DONE; log "HP lr3 done"
  $PYT -B $C/rep118d.py items lr3 $LXML $DL $R/gen/ev_lr3 0:12 eval 512 > $R/logs/ev_lr3.log 2>&1 || return 1; log "EVAL lr3 done"
  $PYT -B $C/rep118d.py reps lr3 $LXML $DL $R/gen/reps_lr3 0:4 64 64 0:1 128 > $R/logs/reps_lr3.log 2>&1 || return 1; touch $R/A1_LR3_DONE; log "A1 replicas lr3 done"
}
CK="500,1000,1500,2000,2500,3000"
run() {   # name scene data loss seed
  local n=$1 sc=$2 data=$3 loss=$4 seed=$5
  [ -f $R/runs/$n/result.json ] && return 0
  rm -rf $R/runs/$n; log "start $n"
  $PY -B $S/train118c.py --scene $sc --data $data --out $R/runs/$n --seed $seed --items 12 --kunit 1 --loss-arm $loss --steps 3000 \
      --stop-dead 1000 --ckpt-steps $CK > $R/logs/run_$n.log 2>&1 || return 1
  log "done $n $(grep -o '"status": "[A-Za-z_0-9]*"' $R/runs/$n/result.json)"
}
trainQ() {
  for s in 10202 10203; do for l in own prd; do run bmw_${l}_ord_s$s bmw $DB $l $s || return 1; done; done
  for s in 10202 10203; do for l in own prd; do run lr3_${l}_ord_s$s lr3 $DL $l $s || return 1; done; done
  until [ -f $R/HP_BMW_DONE ]; do [ -f $R/FAILED ] && return 1; sleep 30; done
  for s in 10202 10203; do for l in own prd; do run bmw_${l}_hp_s$s bmw $R/gen/hp_bmw $l $s || return 1; done; done
  until [ -f $R/HP_LR3_DONE ]; do [ -f $R/FAILED ] && return 1; sleep 30; done
  for s in 10202 10203; do for l in own prd; do run lr3_${l}_hp_s$s lr3 $R/gen/hp_lr3 $l $s || return 1; done; done
}
a1Q() {   # CPU: A1 statistics as soon as the replicas exist
  until [ -f $R/A1_BMW_DONE ] && [ -f $R/A1_LR3_DONE ]; do [ -f $R/FAILED ] && return 1; sleep 60; done
  for sc in bmw lr3; do
    [ -f $R/a1_$sc.json ] || OMP_NUM_THREADS=1 $PY -B $C/a1stat118d.py $R/gen/reps_$sc $R/a1_$sc.json 6 > $R/logs/a1_$sc.log 2>&1 || return 1
    log "A1 statistics $sc done"
  done
}
# every queue fails the whole chain at once (fail writes FAILED and kills the process group)
( genB || fail "genB" ) & PB=$!; ( genL || fail "genL" ) & PL=$!; ( trainQ || fail "train queue" ) & PT=$!; ( a1Q || fail "A1 statistics" ) & PA=$!
wait $PL $PB $PT $PA
[ -f $R/FAILED ] && exit 1
log "generation, training and A1 statistics done"

# ---------------- sets ----------------
$PY -B $C/mkset118d.py $R/gen/reps_bmw $DB $R/sets/DEVHP_bmw 0:4 > $R/logs/mkset_bmw.log 2>&1
$PY -B $C/mkset118d.py $R/gen/reps_lr3 $DL $R/sets/DEVHP_lr3 0:4 > $R/logs/mkset_lr3.log 2>&1
for sc in bmw lr3; do
  D=$DB; [ $sc = lr3 ] && D=$DL
  mkdir -p $R/sets/VAL118C_$sc/val; ln -sfn $D/geometry.npz $R/sets/VAL118C_$sc/geometry.npz; ln -sfn $D/geometry.json $R/sets/VAL118C_$sc/geometry.json
  for i in 000 001 002 003; do ln -sfn $D/val/g$i.npz $R/sets/VAL118C_$sc/val/g$i.npz; done
  ln -sfn $R/gen/ev_$sc $R/sets/EVAL_$sc
done

# ---------------- evaluation of every checkpoint ----------------
specs() {   # scene [steps...]: tags <loss>_<tgt>_s<seed>@<step>; a run stopped early is scored at 3000 with its final state
  local sc=$1; shift
  for d in $R/runs/${sc}_*; do
    local b=$(basename $d); b=${b#${sc}_}; b=${b%_x9000}
    for st in "$@"; do
      local f=$d/ckpt_$(printf %05d $st).pt
      if [ -f $f ]; then echo "$b@$st=$f"; elif [ $st = 3000 ] && [ -f $d/model.pt ] && ! [[ $d == *_x9000 ]]; then echo "$b@$st=$d"; fi
    done
  done
}
# Amendment 1 (execution only, owner 2026-12-08): the 10 independent eval invocations run 4 at a time (separate output files,
# unchanged code / specs / outputs) and the CPU A2 statistics run beside them.
evjob() {   # scene set suffix specs...
  local sc=$1 set=$2 suf=$3; shift 3
  $PY -B $C/eval118d.py $R/sets/${set}_$sc $R/eval/eval_${sc}_${set}${suf}.json "$@" > $R/logs/eval_${sc}_${set}${suf}.log 2>&1 || { log "FAILED eval $sc $set$suf"; touch $R/FAILED; }
}
( [ -f $R/a2.json ] || $PY -B $C/a2stat118d.py $R/gen/frames $AMD $R/a2.json $R/a2_maps.npz > $R/logs/a2.log 2>&1 || { log "FAILED a2"; touch $R/FAILED; } ) &
PA2=$!; EV=()
for sc in bmw lr3; do
  for set in EVAL DEVHP VAL118C; do
    while [ $(jobs -rp | wc -l) -ge 6 ]; do wait -n || true; done      # GPU logger + A2 + 4 evals
    evjob $sc $set "" $(specs $sc 500 1000 1500 2000 2500 3000) & EV+=($!)
  done
  for set in DEVHP VAL118C; do
    while [ $(jobs -rp | wc -l) -ge 6 ]; do wait -n || true; done
    evjob $sc $set _wl118c $(for t in CAND BASE; do for s in 10202 10203 10208; do echo "${t}_s$s=$RC/${t}_${sc}_s$s"; done; done) & EV+=($!)
  done
done
wait $PA2 "${EV[@]}"      # Amendment 1b: never a bare wait (it would also wait for the GPU logger)
[ -f $R/FAILED ] && fail "evaluation / A2 statistics"
log "evaluation done"
log "A2 statistics done"
$PY -B $C/decide118d.py a12 $R $R/a12_rules.json > $R/logs/decide_a12.log 2>&1
log "A1/A2 rules: $(tail -1 $R/logs/decide_a12.log)"

# ---------------- A3 rules and the conditional horizon extension ----------------
$PY -B $C/decide118d.py a3 $R $R/a3_rules.json > $R/logs/decide_a3.log 2>&1
X=$(cat $R/A3X.txt); log "A3 rules: $(tail -1 $R/logs/decide_a3.log)"
if [ "$X" != none ]; then
  for s in 10202 10203; do
    n=bmw_${X}_hp_s${s}_x9000
    [ -f $R/runs/bmw_${X}_hp_s$s/ckpt_03000.pt ] || fail "A3x resume checkpoint missing for $s"
    if ! [ -f $R/runs/$n/result.json ]; then
      rm -rf $R/runs/$n
      log "A3x start $n"
      $PY -B $S/train118c.py --scene bmw --data $R/gen/hp_bmw --out $R/runs/$n --seed $s --items 12 --kunit 1 --loss-arm $X --steps 9000 \
          --stop-dead 1000 --ckpt-steps 5000,7000,9000 --resume $R/runs/bmw_${X}_hp_s$s/ckpt_03000.pt > $R/logs/run_$n.log 2>&1
      log "A3x done $n"
    fi
  done
  $PY -B $C/eval118d.py $R/sets/EVAL_bmw $R/eval/eval_bmw_EVAL.json $(specs bmw 5000 7000 9000) > $R/logs/eval_bmw_EVAL_x.log 2>&1
  $PY -B $C/eval118d.py $R/sets/DEVHP_bmw $R/eval/eval_bmw_DEVHP.json $(specs bmw 5000 7000 9000) > $R/logs/eval_bmw_DEVHP_x.log 2>&1
  $PY -B $C/decide118d.py a3x $R $R/a3x_rules.json > $R/logs/decide_a3x.log 2>&1
  log "A3x: $(tail -1 $R/logs/decide_a3x.log)"
fi
touch $R/STAGEA_DONE; log STAGEA_DONE
