#!/bin/bash
# many.sh SECONDS LIST: the runs of LIST one after the other, each in a process of its own, under ONE taking of the GPU lock (five agents share the lock, and every taking waits in its queue).
# LIST: a line a run: SECONDS LOG SCRIPT args. SCRIPT: a path below this working tree's experiments/; LOG: a path. The seconds of the lines must add up to less than the first argument: a run is stopped by its own
# limit, never by the lock's, which would stop this shell and leave the run's process on the card.
W=$(cd "$(dirname "$0")/../.." && pwd -W); M=C:/Projects/ReST-GI
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$W COFLO158_PATHS=2 COFLO158_BUDGET=256
if [ "$1" = "--inside" ]; then
  while read -r t log script rest; do [ -z "$t" ] && continue
    timeout $t $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $W/experiments/$script $rest > $log 2>&1 < /dev/null; echo "exit $?" >> $log
  done < "$2"; exit 0
fi
bash $M/results/coflo150a/gpu.sh -t $1 bash "$0" --inside "$2"
