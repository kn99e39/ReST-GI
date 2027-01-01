#!/bin/bash
# nelt_run.sh ROOT plan.jsonl networks [seconds]: NeLT in the living room (C:/Projects/NeLT_LR3, scripts/lr3/bench_run.py), through the lock, memory bounded. networks: the folder with static/ and figure@<object>/ (from LabServer69, ~/nelt_lr3/repo/runs/n3000 or n6000: the last checkpoint of each)
cd /c/Projects/NeLT_LR3 || exit 1; export PYTHONUTF8=1
exec bash /c/Projects/ReST-GI/results/coflo150a/gpu.sh -t "${4:-1800}" /c/Projects/NeLT_Reproduction/.venv/Scripts/python C:/Projects/ReST-GI/results/coflo150a/capped.py 30 scripts/lr3/bench_run.py "$1" "$2" "$3"
