#!/bin/bash
# run.sh SCENE LOG SECONDS SCRIPT args: a script of this folder for one of the three scenes, with its generator (results/coflo162/three/<scene>.generator, a file with the path; none: without), through the GPU lock
cd /c/Projects/ReST-GI; O=results/coflo162/three; mkdir -p $O; export THREE_SCENE=$1 PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO158_PATHS=2 COFLO158_BUDGET=256; L=$O/$2.log; T=$3; shift 3
[ -z "$PLAIN" ] && [ -f $O/$THREE_SCENE.generator ] && export COFLO158_GENERATOR=$(cat $O/$THREE_SCENE.generator)
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo162/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
