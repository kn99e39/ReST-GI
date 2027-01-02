#!/bin/bash
# run.sh SCENE LOG SECONDS SCRIPT args: a script of this folder on LR3 as worklog 166 has it (SCENE lr3) or on a Spaceship scene of experiments/coflo162/three.py (pillars, floor), through the GPU lock, with a bound on the process's memory
cd /c/Projects/ReST-GI; O=results/coflo175; mkdir -p $O; K=C:/Projects/ReST-GI/results/coflo140d/shelf
export REUSE_SCENE=$1 PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO140_LR3=C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml COFLO140C_KEPT=$K COFLO140C_DEVICE=.8 COFLO158_DEVICE=.8 COFLO158_PATHS=2 COFLO158_BUDGET=256; L=$O/$2.log; T=$3; shift 3
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo175/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
