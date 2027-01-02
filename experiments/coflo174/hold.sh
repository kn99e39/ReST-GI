#!/bin/bash
# hold.sh SECONDS "LOG SECONDS SCRIPT args" ..: several scripts of this folder one after the other inside ONE hold of the GPU lock (results/coflo150a/gpu.sh; SECONDS: the limit of the whole hold, 600 at
# most), each under its own time limit and the bound on its memory, each with its own log in results/coflo174. Environment as run.sh. Five sessions share the lock: a wait in its queue for every script would
# take longer than the scripts
HERE=$(cd "$(dirname "$0")" && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo174; mkdir -p $O
export COFLO174_ROOT=${COFLO174_ROOT:-$(cd "$HERE/../.." && pwd -W)}
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$COFLO174_ROOT COFLO158_PATHS=2 COFLO158_BUDGET=256 COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$M/results/coflo140d/shelf
if [ "$1" = "--inside" ]; then
  shift; cd "$COFLO174_ROOT"
  for step in "$@"; do
    set -- $step; L=$O/$1.log; T=$2; shift 2
    echo "start $(date +%T)" > $L; timeout $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $HERE/"$@" >> $L 2>&1 < /dev/null; echo "exit $? $(date +%T)" >> $L
  done; exit 0
fi
T=$1; shift; bash $M/results/coflo150a/gpu.sh -t $T bash $HERE/hold.sh --inside "$@"
