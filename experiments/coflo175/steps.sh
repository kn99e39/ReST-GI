#!/bin/bash
# steps.sh SCENE STEP[@SCENE]:SECONDS ..: steps one process after the other (called by all.sh under one hold of the GPU lock). Each step has its own time limit, so that no process outlives the hold. A step is for the
# scene of the first argument unless it names another (times@lr3:120).
#   reuse (E study: reuse_SCENE.json, reuse_SCENE_masks.pt)   pictures (pictures_SCENE.json/.npz; needs the masks)   times (times_SCENE.json)   test (test_SCENE.json: ArmFactors without a plan is KeptFactors to the bit)   probe
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo175; E=C:/Projects/ReST-GI/experiments/coflo175; first=$1; shift
run() { t=$1; shift; echo "== $REUSE_SCENE: $* (limit $t s, $(date +%T))"; timeout $t external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 "$@"; echo "== exit $? ($(date +%T))"; }
for step in "$@"; do
  n=${step%%:*}; t=${step##*:}; s=$first; case $n in *@*) s=${n##*@}; n=${n%%@*};; esac; export REUSE_SCENE=$s
  case $n in
    reuse) run $t $E/reuse.py $O/reuse_$s;;
    pictures) run $t $E/pictures.py $O/reuse_${s}_masks.pt $O/pictures_$s;;
    times) run $t $E/times.py $O/times_$s.json;;
    alone) TIMES_ALONE=1 run $t $E/times.py $O/times_$s.json;;
    test) run $t $E/test_arm_factors.py $O/test_$s.json;;
    probe) run $t $E/probe.py $O/probe_$s.json;;
  esac
done
