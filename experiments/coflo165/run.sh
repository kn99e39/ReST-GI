#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder through the GPU lock, with a bound on the process's memory (results/coflo150a)
cd /c/Projects/ReST-GI; O=results/coflo165; mkdir -p $O; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO158_PATHS=2 COFLO158_BUDGET=256; L=$O/$1.log; T=$2; shift 2
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo165/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
