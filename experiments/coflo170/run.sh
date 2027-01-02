#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder through the GPU lock, with a bound on the process's memory (results/coflo150a). The package coflo is that of the checkout this folder lies in
# (a worktree of worklog 170, or the main checkout after the merge); data and the lock are those of C:/Projects/ReST-GI.
R=$(cd "$(dirname "$0")/../.." && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo170; mkdir -p $O; cd "$R" || exit 1
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="$R" COFLO170_ROOT="$R" COFLO158_PATHS=2 COFLO158_BUDGET=256
export COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$M/results/coflo140d/shelf
export COFLO150_RESPONSES=$M/results/coflo150/responses COFLO153_MODEL=$M/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
L=$O/$1.log; T=$2; shift 2
bash $M/results/coflo150a/gpu.sh -t $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 "$R/experiments/coflo170/$1" "${@:2}" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
