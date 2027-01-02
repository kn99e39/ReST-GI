#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder through the GPU lock, with a bound on the process's memory (results/coflo150a). The package coflo is the one of COFLO174_ROOT (by default the
# checkout that this folder lies in: a worktree runs its own code); data and results lie in the main checkout (results/coflo174). LR3 as worklog 166 has it, the Spaceship scenes as worklog 165 has them
HERE=$(cd "$(dirname "$0")" && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo174; mkdir -p $O
export COFLO174_ROOT=${COFLO174_ROOT:-$(cd "$HERE/../.." && pwd -W)}
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$COFLO174_ROOT COFLO158_PATHS=2 COFLO158_BUDGET=256 COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$M/results/coflo140d/shelf
L=$O/$1.log; T=$2; shift 2; cd "$COFLO174_ROOT"
bash $M/results/coflo150a/gpu.sh -t $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $HERE/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
