#!/bin/bash
# dnr_run.sh ROOT plan.jsonl [seconds]: dnr_run.py in the release's folder and environment (../dnr/run_dnr_local.bat), through the lock; nothing is written into the release
H=/c/Users/dna10; export CUDA_PATH="C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8" PATH="$H/xb_src/build/mitsuba-3.5.0-cuda_rgb/Release:/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
D=$(cygpath -m "$(cd "$(dirname "$0")" && pwd)"); cd $H/ReST-GI-Datasets/external/original/dnr_repo/repo || exit 1
exec bash /c/Projects/ReST-GI/results/coflo150a/gpu.sh -t "${3:-1800}" $H/xb_envs/dnr/Scripts/python.exe "$D/dnr_run.py" "$1" "$2"
