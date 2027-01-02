#!/bin/bash
# run_ship.sh SCENE LOG SECONDS SCRIPT args: a script of this folder on a Spaceship scene of experiments/coflo162/three.py, through the GPU lock, with a bound on the process's memory
cd /c/Projects/ReST-GI; O=results/coflo167; mkdir -p $O; export SUB_SCENE=$1 PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO158_PATHS=2 COFLO158_BUDGET=256; L=$O/$2.log; T=$3; shift 3
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo167/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
