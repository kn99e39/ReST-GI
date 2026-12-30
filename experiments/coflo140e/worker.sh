#!/bin/bash
# worker.sh NAME [extra]: detached, LabServer69: worklog 140E, second stage: one of any number of programs that trace the light: for each scene the eight held placements (two halves), then the 1,500 of the training. What comes to the ship by way of floor and pillars
# is traced three times a placement in the scenes with pillars (parts.py: nearly all of the noise is there), once in the original one. One that stands still for three minutes is ended and begun again.
# extra: gives its memory back while a training runs (file ``hold``, second.sh).
. $HOME/rest_coflo140/dev/ship/work/env.sh; D=$HOME/rest_coflo140/dev/at140e; ST=$D/many.status; say() { echo "$* $(date +%T)" >> $ST; }; k=$1; X=$D/merged; mkdir -p $D/out; cd $X/experiments/coflo140e
export SHIPS_KEPT=$D/kept COFLO158_PARTS=$HOME/rest_coflo140/dev/ship/parts PYTHONPATH=$X:$X/experiments/coflo140 COFLO158_DEVICE=.14 LIGHT_CLAIM=1 BEAT=$D/beat_$k; [ "$2" = extra ] && export LIGHT_HOLD=$D/hold; free() { while [ -n "$LIGHT_HOLD" ] && [ -e "$LIGHT_HOLD" ]; do sleep 2; done; }
guarded() { touch $BEAT; "$@" >> $D/out/worker_$k.log 2>&1 & p=$!; while kill -0 $p 2>/dev/null; do sleep 3; [ $(( $(date +%s) - $(stat -c %Y $BEAT) )) -gt 180 ] && { say "STUCK worker $k: ended"; kill -9 $p; }; done; wait $p; }
for w in original pillars floor; do [ $w = original ] && export LIGHT_REST=1 || export LIGHT_REST=3
  for part in "held 8 2" "many 1500 1"; do try=1; while [ $try -le 6 ]; do free; guarded $PY -u -B light.py $w $D/light $part; c=$?; [ -n "$LIGHT_HOLD" ] && [ -e "$LIGHT_HOLD" ] && continue; [ $c = 0 ] && break; say "worker $k $w $part try $try exit $c"; try=$((try + 1)); sleep 5; done; done; say "worker $k is through $w: $(ls $D/light/$w/many | grep -c 'pt$') placements"; done
