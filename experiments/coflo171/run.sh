#!/bin/bash
# run.sh LOG SECONDS SCENE SCRIPT args: a script of this folder through the GPU lock, with a bound on the process's memory (results/coflo150a); SCENE: lr3 | pillars | dining (lib171.load). The scenes' files are those
# of worklog 170 (experiments/coflo170/run.sh): the partition in force and the generators of worklogs 140D, 162 and 141B.
M=C:/Projects/ReST-GI; O=$M/results/coflo171; mkdir -p $O; cd $M || exit 1
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$M COFLO158_PATHS=2 COFLO158_BUDGET=256 COFLO171_SCENE=$3
export COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$M/results/coflo140d/shelf COFLO140C_DEVICE=.85
export COFLO150_RESPONSES=$M/results/coflo150/responses COFLO153_MODEL=$M/results/coflo141b/dining_nofit_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
L=$O/$1.log; T=$2; shift 3
bash $M/results/coflo150a/gpu.sh -t $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $M/experiments/coflo171/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
