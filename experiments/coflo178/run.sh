#!/bin/bash
# run.sh LOG SECONDS SCRIPT args: a script of this folder through the GPU lock, with a bound on the process's memory (results/coflo150a); the package coflo is that of the checkout this file lies in, the log goes to
# C:/Projects/ReST-GI/results/coflo178 (results/ is in the main checkout alone). The scripts set what each scene's own scripts set (scenes178.py).
H=$(cd "$(dirname "$0")" && pwd -W); R=$(cd "$H/../.." && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo178; mkdir -p $O; cd "$R"
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="$R"; L=$O/$1.log; T=$2; shift 2
bash $M/results/coflo150a/gpu.sh -t $T $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 "$H"/"$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
