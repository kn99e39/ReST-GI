#!/bin/bash
# all.sh SCENE LOG SECONDS STEP:SECONDS ..: several steps of one scene (steps.sh) under ONE hold of the GPU lock, so that they do not wait in the queue one by one. SECONDS: the limit of the hold (at most 600), above the sum of the steps' limits.
cd /c/Projects/ReST-GI; O=results/coflo175; mkdir -p $O; K=C:/Projects/ReST-GI/results/coflo140d/shelf
export REUSE_SCENE=$1 PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$K COFLO140C_DEVICE=.8 COFLO158_DEVICE=.8 COFLO150_DEVICE=.8 COFLO158_PATHS=2 COFLO158_BUDGET=256; s=$1; L=$O/$2.log; T=$3; shift 3
bash results/coflo150a/gpu.sh -t $T bash experiments/coflo175/steps.sh $s "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
