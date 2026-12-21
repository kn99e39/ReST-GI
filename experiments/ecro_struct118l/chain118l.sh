#!/bin/bash
# WL118L chain on LabServer69 (detached: setsid nohup bash chain118l.sh <mode> > ... 2>&1 < /dev/null &).
#   primary  frozen run: protocol check, arms (hash check), tests, generation (NW concurrent arm workers), stats + strat per arm as
#            soon as its validation items exist, training probes (one trainer at a time, arms in order), previews, rules
#   dev      the same pipeline unfrozen at the gen114a dev budget (2 + 2 items, spp / 16), 30 training steps on 2 items
#   probe    B0 and L0 only, 1 + 1 items at the full budget, 60 training steps on 1 item (time / memory measurement)
set -E -o pipefail
MODE=${1:?mode}
R=$HOME/rest_struct118l; REPO=$R/repo; C=$REPO/experiments/ecro_struct118l; S=$REPO/experiments/ecro_stab118c
OUT=$R/results/$MODE
rm -rf $OUT/claims
mkdir -p $OUT/logs $OUT/arms $OUT/runs $OUT/claims $OUT/render
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}
unset STRUCT118L_DEV STRUCT118L_PROBE WL114A_DEV WL118B_ORIG_LOOP RT117_MI_SYSTEM RT117_MI_DIR WL114A_KSTAR
BXML=$HOME/bmw27_scenes/scene_v2_original/scene_bmw118b.xml
LXML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
ST=$OUT/chain.status; LOG=$OUT/chain.log
NW=${NW:-3}
GEN_TIMEOUT=${GEN_TIMEOUT:-4h}; TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-1h}
ALL="B0 L0 B1 B2 B3 B4 B5 B6 B7 L1 L2 L3"
case $MODE in
  primary) STEPS=600; ITEMS=12; ARMS=$ALL ;;
  dev)     export STRUCT118L_DEV=1; STEPS=30; ITEMS=2; ARMS=$ALL ;;
  probe)   export STRUCT118L_PROBE=1; STEPS=60; ITEMS=1; ARMS="B0 L0" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac

log() { echo "$(date -Is) $*" >> $LOG; }
BG=""
kill_bg() { for p in $BG; do kill $p 2>/dev/null || true; done; }
fail() { trap - ERR; log "FAILED $*"; echo "FAILED $* $(date -Is)" > $ST; kill_bg; trap '' TERM; kill -TERM 0 2>/dev/null || true; exit 1; }
trap 'fail "ERR line $LINENO"' ERR

echo "RUNNING start $(date -Is)" > $ST
log "BEGIN mode $MODE commit $(cat $R/COMMIT 2>/dev/null || echo none) arms [$ARMS] NW $NW env DEV=${STRUCT118L_DEV:-0} PROBE=${STRUCT118L_PROBE:-0}"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $OUT/logs/gpu.csv 2>/dev/null &
BG="$BG $!"
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory --format=csv,noheader -l 30 >> $OUT/logs/gpu_apps.csv 2>/dev/null &
BG="$BG $!"

if [ $MODE = primary ]; then
  $PY -B $C/make_protocol118l.py check $C/protocol/protocol118l.json $REPO $BXML $LXML > $OUT/logs/protocol.log 2>&1 || fail protocol_check
fi
$PY -B $C/arms118l.py make $BXML $LXML $OUT/scenes > $OUT/logs/arms.log 2>&1 || fail arms
if [ $MODE = primary ]; then
  $PY -B $C/make_protocol118l.py check-arms $C/protocol/protocol118l.json $OUT/scenes >> $OUT/logs/protocol.log 2>&1 || fail arms_check
fi
log "arms ok"
if [ $MODE != probe ]; then
  echo "RUNNING tests $(date -Is)" > $ST
  $PY -B $C/tests118l.py $OUT/scenes $OUT/tests.json > $OUT/logs/tests.log 2>&1 || true
  $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['all_pass'] else 1)" $OUT/tests.json || fail tests
  log "tests pass"
fi

gen_worker() {
  trap - ERR
  for a in $ARMS; do
    mkdir $OUT/claims/$a 2>/dev/null || continue
    d=$OUT/arms/$a
    for try in 1 2; do
      timeout $GEN_TIMEOUT $PY -B $C/gen118l.py $a $OUT/scenes/$a/scene.xml $d >> $OUT/logs/gen_$a.log 2>&1 && break
      log "gen $a try $try failed"; sleep 30
    done
    if [ -f $d/VAL_DONE ]; then log "gen done $a"; else touch $d/GEN_FAILED; log "GEN_FAILED $a"; fi
  done
}
stats_loop() {
  trap - ERR
  for a in $ARMS; do
    d=$OUT/arms/$a
    until [ -e $d/VAL_DONE ] || [ -e $d/GEN_FAILED ]; do sleep 20; done
    [ -e $d/VAL_DONE ] || continue
    $PY -B $C/stats118l.py $a $d $d/stats.json > $OUT/logs/stats_$a.log 2>&1 || log "stats $a failed"
    $PY -B $C/strat118l.py $a $d $d/strat.json > $OUT/logs/strat_$a.log 2>&1 || log "strat $a failed"
    log "stats done $a"
  done
}
train_loop() {
  trap - ERR
  for a in $ARMS; do
    d=$OUT/arms/$a
    until [ -e $d/TRAIN_DONE ] || [ -e $d/GEN_FAILED ]; do sleep 20; done
    [ -e $d/TRAIN_DONE ] || continue
    sc=bmw; [[ $a == L* ]] && sc=lr3
    for s in 10202 10203; do
      o=$OUT/runs/${a}_s$s
      if [ -f $o/result.json ] && grep -q '"status": "completed"' $o/result.json; then continue; fi
      rm -f $o/TRAIN_FAILED
      for try in 1 2; do
        timeout $TRAIN_TIMEOUT $PY -B $S/train118c.py --scene $sc --data $d --out $o --seed $s --items $ITEMS --kunit rule --arm base \
          --steps $STEPS --no-term-grads > $OUT/logs/train_${a}_s${s}_try$try.log 2>&1 && break
        log "train $a $s try $try failed"; sleep 30
      done
      if [ -f $o/result.json ] && grep -q '"status": "completed"' $o/result.json; then log "train done $a $s"
      else mkdir -p $o; touch $o/TRAIN_FAILED; log "TRAIN_FAILED $a $s"; fi
    done
  done
}

echo "RUNNING generation $(date -Is)" > $ST
WP=""
for w in $(seq 1 $NW); do gen_worker & WP="$WP $!"; sleep 20; done
BG="$BG $WP"
stats_loop & SPID=$!
train_loop & TPID=$!
BG="$BG $SPID $TPID"
for p in $WP; do wait $p || true; done
log "generation finished"
echo "RUNNING previews / probes $(date -Is)" > $ST
$PY -B $C/render118l.py $OUT/scenes $OUT/render $ARMS > $OUT/logs/render.log 2>&1 || log "render failed"
wait $SPID || true
log "stats finished"
wait $TPID || true
log "training probes finished"
if [ $MODE != probe ]; then
  $PY -B $C/decide118l.py $OUT $OUT/verdicts.json $(echo $ARMS | tr ' ' ',') > $OUT/logs/decide.log 2>&1 || fail decide
fi
n_fail=$( { ls $OUT/arms/*/GEN_FAILED 2>/dev/null || true; } | wc -l )
t_fail=$( { ls $OUT/runs/*/TRAIN_FAILED 2>/dev/null || true; } | wc -l )
n_stats=$( { ls $OUT/arms/*/stats.json 2>/dev/null || true; } | wc -l )
kill_bg
log "DONE gen_failed $n_fail train_failed $t_fail stats $n_stats"
echo "DONE $(date -Is) gen_failed $n_fail train_failed $t_fail stats $n_stats" > $ST
