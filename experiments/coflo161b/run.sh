#!/bin/bash
# run.sh LOG SCRIPT args: a script on the merged code of the main checkout through the GPU lock (T: its limit in seconds)
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO158_PATHS=2; L=results/coflo162/$1.log; shift
bash results/coflo150a/gpu.sh -t ${T:-300} external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
