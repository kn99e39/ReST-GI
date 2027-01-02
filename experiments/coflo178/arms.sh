#!/bin/bash
# arms.sh LOG SECONDS SCENE ARM..: frames.py for each ARM (dense_0, sparse_0, exact_0, ..) in a process of its own, one after the other while this holds the GPU lock once (SECONDS for all of them), each under a
# bound on its memory; the rows go to C:/Projects/ReST-GI/results/coflo178/frames_SCENE.json (frames_SCENE$COFLO178_TAG.json), the images to frames_SCENE_<arm>.npz. The package coflo is that of the checkout this file lies in.
H=$(cd "$(dirname "$0")" && pwd -W); R=$(cd "$H/../.." && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo178
if [ "$1" = "--inside" ]; then
  S=$2; shift 2
  for a in "$@"; do echo "== $a $(date +%T)"; $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 "$H/frames.py" $S $O/frames_$S$COFLO178_TAG.json $a; echo "== $a exit $?"; done
  exit 0
fi
if [ -e "$O/$1.skip" ]; then echo "$1: not launched ($O/$1.skip)"; exit 0; fi        # a chain that runs can be thinned without stopping anything: LOG.skip: this launch is left out;
if [ -e "$O/$1.plan" ]; then mapfile -t plan < "$O/$1.plan"; exec bash "$H/together.sh" "$1" "${plan[@]}"; fi          # LOG.plan (first line the seconds, then a step a line): together.sh runs that in its place
mkdir -p $O; cd "$R"; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="$R"; L=$O/$1.log; T=$2; shift 2
bash $M/results/coflo150a/gpu.sh -t $T bash "$H/arms.sh" --inside "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
