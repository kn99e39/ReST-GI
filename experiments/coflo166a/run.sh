#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder (worklogs 166A and 179) through the GPU lock, with a bound on the process's memory (results/coflo150a). The package coflo is that of the working tree this file lies in
# (first.py); raw data goes to C:/Projects/ReST-GI/results/coflo166a. What each scene's own scripts set is set by the script itself (picks.py).
W=$(cd "$(dirname "$0")/../.." && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo166a; mkdir -p $O
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$W COFLO158_PATHS=2 COFLO158_BUDGET=256; L=$O/$1.log; T=$2; shift 2
bash $M/results/coflo150a/gpu.sh -t $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $W/experiments/coflo166a/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
