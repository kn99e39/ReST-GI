#!/bin/bash
# on.sh [-t s] <log> <script, full path> args: a script on the worktree's code through the GPU lock
T=170; [ "$1" = "-t" ] && { T=$2; shift 2; }; L=$1; shift; cd /c/Projects/ReST-GI; R=C:/Projects/ReST-GI_wt161a
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="$R"
bash results/coflo150a/gpu.sh -t $T external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
