#!/bin/bash
# steps.sh LOG SECONDS "SCENE SCRIPT args" ["SCENE SCRIPT args" ..]: several scripts of this folder one after the other inside ONE hold of the GPU lock (results/coflo150a/gpu.sh; SECONDS bounds them all together), each in its
# own process with a bound on its memory. A step that fails does not stop the next; every step has its own time limit, what is left of SECONDS less 10, so that no step outlives the hold. The scenes' files: run.sh.
M=C:/Projects/ReST-GI; O=$M/results/coflo171; mkdir -p $O; cd $M || exit 1
if [ "$1" = "--inside" ]; then
  end=$((EPOCHSECONDS + $2 - 10)); shift 2
  for step in "$@"; do
    set -- $step; export COFLO171_SCENE=$1; shift; left=$((end - EPOCHSECONDS))
    printf '== %s: %s (%(%T)T, %s s left)\n' "$COFLO171_SCENE" "$*" -1 "$left"
    [ "$left" -lt 20 ] && { echo "not started: no time left"; continue; }
    timeout $left $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $M/experiments/coflo171/"$@" < /dev/null; echo "exit $?"
  done
  exit 0
fi
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$M COFLO158_PATHS=2 COFLO158_BUDGET=256
export COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$M/results/coflo140d/shelf COFLO140C_DEVICE=.85
export COFLO150_RESPONSES=$M/results/coflo150/responses COFLO153_MODEL=$M/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
L=$O/$1.log; T=$2; shift 2
bash $M/results/coflo150a/gpu.sh -t $T bash $M/experiments/coflo171/steps.sh --inside $T "$@" > $L 2>&1 < /dev/null; echo "launch exit $?" >> $L
