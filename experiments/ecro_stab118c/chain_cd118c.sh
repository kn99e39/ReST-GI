#!/bin/bash
# WL118C Stage C -> D chain (LabServer69; detached with setsid; resumable: a run with result.json / an output file is skipped).
# Protocol: protocol/stageCD_118c.json (frozen before any candidate step). One chain, automatic gates, no manual step:
#   tests -> Stage C (BMW queue | LR3 queue + fresh held-out generation) -> GATE_C -> (PASS) Stage D training (BMW queue | LR3 queue)
#   -> stability rule -> optional third BMW seed -> evaluation (tables, contracts, BMW frames, LR3 renders, dark) -> CHAIN_CD_DONE.
# FAIL of Stage C writes STAGEC_FAIL and ends (no Stage D). Any error writes FAILED.
set -E -o pipefail
B=$HOME/rest_stab118c; C=$B/repo_cd/experiments/ecro_stab118c; R=$B/results/stageCD; A=$B/results/stageA; mkdir -p $R/logs
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
PYT=$HOME/venvs/transgi/bin/python
PYM=$PY                                   # env117 (Mitsuba 3.8.0) runs inside the trainer venv
DB=$B/bmw/primary/data; DL=$HOME/rest_wl114b/data_lr3/data; H=$HOME/rest_wl114c/results/VDEN; W114=$HOME/rest_wl114c
BXML=$B/bmw/scene_v2/scene_bmw118b.xml; BEXP=$B/bmw/scene_v2/export_bmw118b.json
LXML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}
log() { echo "$(date -u +%FT%TZ) $*" >> $R/logs/chain.log; }
fail() { log "FAILED $*"; touch $R/FAILED; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $R/logs/gpu.log 2>&1 &
GL=$!
trap 'kill $GL 2>/dev/null' EXIT
log "chainCD start commit $(cat $B/repo_cd/COMMIT)"
until [ -f $A/STAGEA_DONE ]; do [ -f $A/FAILED ] && fail "stage A failed"; sleep 60; done

run() {   # name, train118c args...
  local n=$1; shift
  [ -f $R/$n/result.json ] && { log "skip $n"; return 0; }
  rm -rf $R/$n
  log "start $n"
  $PY -B $C/train118c.py --out $R/$n "$@" > $R/logs/$n.log 2>&1 || fail "run $n rc=$?"
  log "done $n $(grep -o '"status": "[A-Za-z_0-9]*"' $R/$n/result.json)"
}
SC="--items all --kunit 1 --steps 3000 --val-every 250 --val-items 0:4"

# ---- tests (candidate-free) ----
$PY -B $C/test118c.py > $R/logs/test118c.log 2>&1 || fail "test118c"
log "tests pass"

# ---- Stage C ----
bmw_c() {
  run BASE_bmw_s10202 --scene bmw --data $DB --seed 10202 $SC --loss-arm own --stop-dead 1000
  $PY -B $C/auth118c.py $R/BASE_bmw_s10202/steps.jsonl $A/A1_bmw128_k1_s10202/steps.jsonl $R/auth_base_bmw_10202.json >> $R/logs/auth.log 2>&1 || fail auth_bmw
  grep -q '"equal_within_1e-6": true' $R/auth_base_bmw_10202.json || fail "BASE_bmw_s10202 differs from Stage A"
  log "auth BASE_bmw_s10202 = Stage A $(tr -d '\n ' < $R/auth_base_bmw_10202.json)"
  for s in 10202 10203 10208; do
    run CAND_bmw_s$s --scene bmw --data $DB --seed $s $SC --loss-arm prd --ckpt-steps 1000,2000,3000
    [ $s = 10202 ] || run BASE_bmw_s$s --scene bmw --data $DB --seed $s $SC --loss-arm own --stop-dead 1000
  done
  log "bmw stage C done"
}
lr3_c() {
  run BASE_lr3_s10202 --scene lr3 --data $DL --seed 10202 $SC --loss-arm own
  $PY -B $C/auth118c.py $R/BASE_lr3_s10202/steps.jsonl $H/F_10202/steps.jsonl $R/auth_base_lr3_10202.json >> $R/logs/auth.log 2>&1 || fail auth_lr3
  grep -q '"equal_within_1e-6": true' $R/auth_base_lr3_10202.json || fail "BASE_lr3_s10202 differs from WL114C F_10202"
  log "auth BASE_lr3_s10202 = WL114C F_10202 $(tr -d '\n ' < $R/auth_base_lr3_10202.json)"
  for s in 10202 10203 10208; do
    run CAND_lr3_s$s --scene lr3 --data $DL --seed $s $SC --loss-arm prd --ckpt-steps 1000,2000,3000
    [ $s = 10202 ] || run BASE_lr3_s$s --scene lr3 --data $DL --seed $s $SC --loss-arm own
  done
  log "lr3 stage C done"
  # fresh held-out lights (Mitsuba; small GPU share)
  [ -f $R/held_lr3/HELD_DONE ] || { $PYT -B $C/held118c.py lr3 $LXML $DL $R/held_lr3 4 118410 > $R/logs/held_lr3.log 2>&1 && touch $R/held_lr3/HELD_DONE; } || fail held_lr3
  [ -f $R/held_bmw/HELD_DONE ] || { $PYM -B $C/held118c.py bmw $BXML $DB $R/held_bmw 4 118400 > $R/logs/held_bmw.log 2>&1 && touch $R/held_bmw/HELD_DONE; } || fail held_bmw
  log "held-out generated: bmw $(tr -d '\n ' < $R/held_bmw/held_check.json) lr3 $(tr -d '\n ' < $R/held_lr3/held_check.json)"
}
bmw_c & P1=$!
lr3_c & P2=$!
wait $P1 || fail "bmw stage C"
wait $P2 || fail "lr3 stage C"
[ -f $R/floors.json ] || { $PY -B $C/gate118c.py floor bmw $DB 0:4 $R/floors.json && $PY -B $C/gate118c.py floor lr3 $DL 0:4 $R/floors.json; } >> $R/logs/gate.log 2>&1 || fail floors
$PY -B $C/gate118c.py stageC $R $R/floors.json $R/GATE_C.json >> $R/logs/gate.log 2>&1 || fail gateC
G=$($PY -c "import json; print(json.load(open('$R/GATE_C.json'))['GATE_C'])")
log "GATE_C $G"
if [ "$G" != PASS ]; then touch $R/STAGEC_FAIL; log "STAGEC_FAIL: intervention ends (no Stage D)"; touch $R/CHAIN_CD_DONE; log CHAIN_CD_DONE; exit 0; fi

# ---- Stage D training ----
SD="--items all --kunit 1 --steps 24000 --no-term-grads --log-full 0 --log-every 100 --val-every 1000 --val-items 0:4 --ckpt-every 6000"
full() {  # scene data seed loss-arm prefix
  run FULL_$1_s$3 --scene $1 --data $2 --seed $3 $SD --loss-arm $4 --resume $R/$5_$1_s$3/ckpt_03000.pt
}
bmw_d() {
  full bmw $DB 10202 prd CAND; full bmw $DB 10203 prd CAND
  $PY -B $C/gate118c.py stageD $R $R/floors.json $R/GATE_D.json FULL_bmw_s10202 FULL_bmw_s10203 >> $R/logs/gate.log 2>&1 || fail gateD_bmw
  n=$($PY -c "import json; r=json.load(open('$R/GATE_D.json'))['runs']; print(sum(r[t]['stable_and_progress'] for t in ('FULL_bmw_s10202','FULL_bmw_s10203')))")
  if [ "$n" = 1 ]; then log "BMW seeds disagree: third realization 10208"; full bmw $DB 10208 prd CAND
    $PY -B $C/gate118c.py stageD $R $R/floors.json $R/GATE_D.json FULL_bmw_s10208 >> $R/logs/gate.log 2>&1 || fail gateD_bmw3; fi
  # matched BMW baseline continues only if it is not dead at its Stage C end (baseline stop rule)
  for s in 10202 10203 10208; do
    st=$($PY -c "import json; print(json.load(open('$R/BASE_bmw_s$s/result.json'))['status'])")
    if [ "$st" = completed ]; then
      dead=$($PY -c "import json,sys; sys.path.insert(0,'$C'); import gate118c as g; print(g.hist_collapse(g.load('$R/BASE_bmw_s$s')[1])[0])")
      [ "$dead" = True ] || { log "BASE_bmw_s$s alive at 3000: matched baseline continues"; full bmw $DB $s own BASE; }
    fi
  done
  log "bmw stage D training done"
}
lr3_d() {
  for s in 10202 10203 10208; do full lr3 $DL $s prd CAND; done
  $PY -B $C/gate118c.py stageD $R $R/floors.json $R/GATE_D.json FULL_lr3_s10202 FULL_lr3_s10203 FULL_lr3_s10208 >> $R/logs/gate.log 2>&1 || fail gateD_lr3
  log "lr3 stage D training done"
}
bmw_d & P1=$!
lr3_d & P2=$!
wait $P1 || fail "bmw stage D"
wait $P2 || fail "lr3 stage D"

# ---- Stage D evaluation ----
E=$R/eval; mkdir -p $E/baselines
for s in 10202 10203 10208; do   # WL114C VDEN F checkpoints as train118c-style run dirs (read-only symlink + meta)
  d=$E/baselines/VDEN_F_lr3_s$s; mkdir -p $d; [ -e $d/model.pt ] || ln -s $H/F_$s/model.pt $d/model.pt
  echo "{\"seed\": $s, \"k\": 1.0, \"arm\": \"base\", \"source\": \"WL114C VDEN F_$s (authenticated)\"}" > $d/meta.json
done
FB=$(ls -d $R/FULL_bmw_s* | xargs -n1 basename); FL=$(ls -d $R/FULL_lr3_s* | xargs -n1 basename)
specs() { for t in "$@"; do echo "$t=$R/$t"; done; }
$PY -B $C/evaltab118c.py $R/held_bmw $B/bmw/primary/aux118b.npz $E/tab_bmw_held.json val $(specs $FB BASE_bmw_s10202 BASE_bmw_s10203 BASE_bmw_s10208) > $E/log_tab_bmw_held.log 2>&1 || fail tab_bmw_held
$PY -B $C/evaltab118c.py $DB $B/bmw/primary/aux118b.npz $E/tab_bmw_test.json test $(specs $FB BASE_bmw_s10202) > $E/log_tab_bmw_test.log 2>&1 || fail tab_bmw_test
$PY -B $C/evaltab118c.py $DB $B/bmw/primary/aux118b.npz $E/tab_bmw_val.json val $(specs $FB BASE_bmw_s10202) > $E/log_tab_bmw_val.log 2>&1 || fail tab_bmw_val
LB="VDEN_F_lr3_s10202=$E/baselines/VDEN_F_lr3_s10202 VDEN_F_lr3_s10203=$E/baselines/VDEN_F_lr3_s10203 VDEN_F_lr3_s10208=$E/baselines/VDEN_F_lr3_s10208"
$PY -B $C/evaltab118c.py $R/held_lr3 $W114/aux114c.npz $E/tab_lr3_held.json val $(specs $FL) $LB > $E/log_tab_lr3_held.log 2>&1 || fail tab_lr3_held
$PY -B $C/evaltab118c.py $DL $W114/aux114c.npz $E/tab_lr3_val.json val $(specs $FL) $LB > $E/log_tab_lr3_val.log 2>&1 || fail tab_lr3_val
log "tables done"
$PY -B $C/contract118c.py $DB $E/contract_bmw.json $(specs $FB BASE_bmw_s10202) > $E/log_contract_bmw.log 2>&1 || fail contract_bmw
$PY -B $C/contract118c.py $DL $E/contract_lr3.json $(specs $FL) VDEN_F_lr3_s10202=$E/baselines/VDEN_F_lr3_s10202 > $E/log_contract_lr3.log 2>&1 || fail contract_lr3
log "contracts done"
( cd $C/../ecro_lr3_114c && WL114C_XML=$LXML $PYT -B eval114c.py $DL $E/lr3_render \
    CTRL_VDEN_F_10202=$H/F_10202 $(for t in $FL; do echo "$t=$R/$t"; done) ) > $E/log_lr3_render.log 2>&1 || fail lr3_render
( cd $C/../ecro_lr3_114c && $PYT -B dark114c.py $DL $W114/aux114c.npz $W114/hp $E/dark_lr3.json CTRL_VDEN_F_10202=$H/F_10202:F \
    $(for t in $FL; do echo "$t=$R/$t:F"; done) ) > $E/log_dark_lr3.log 2>&1 || fail dark_lr3
log "lr3 renders and dark done"
$PYM -B $C/frames118c.py $BXML $BEXP $DB $E/bmw_frames 65536 1024 256 oracle=oracle $(specs $FB BASE_bmw_s10202) > $E/log_bmw_frames.log 2>&1 || fail bmw_frames
grep -q FRAMES_COMPLETE $E/log_bmw_frames.log || fail "bmw frames incomplete"
log "bmw frames done"
touch $R/CHAIN_CD_DONE
log CHAIN_CD_DONE
