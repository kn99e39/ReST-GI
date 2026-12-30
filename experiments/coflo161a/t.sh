#!/bin/bash
# t.sh <log name> <unittest args..>: tests of the worktree through the GPU lock
cd /c/Projects/ReST-GI_wt161a; n=$1; shift; export PYTHONUTF8=1 PYTHONPATH="C:/Projects/ReST-GI_wt161a" MI_DEFAULT_VARIANT=cuda_ad_rgb
bash /c/Projects/ReST-GI/results/coflo150a/gpu.sh -t 200 /c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -m unittest "$@" > /c/Projects/ReST-GI/results/coflo161a/t_$n.log 2>&1 < /dev/null; echo "exit $?" >> /c/Projects/ReST-GI/results/coflo161a/t_$n.log
