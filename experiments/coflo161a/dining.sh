#!/bin/bash
# on.sh [-t s] <log> <script, full path> args: a script on the worktree's code (experiments/coflo155 and coflo152 on its path), through the GPU lock
T=175; [ "$1" = "-t" ] && { T=$2; shift 2; }
R=C:/Projects/ReST-GI_wt161a; L=$1; shift; cd /c/Projects/ReST-GI
export COFLO152_PATH="$R" COFLO153_MODEL=C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt COFLO153_REFERENCE=C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz
bash results/coflo150a/dining.sh -t $T $R $L C:/Projects/ReST-GI/results/coflo155a/on_path.py "$@"
