#!/bin/bash
# run.sh: worklog 180: the three scenes: light.py on the host (one process at a time, a bound of 12 GB on its memory), then held.py of all three in ONE hold of the GPU lock.
cd /c/Projects/ReST-GI; O=C:/Projects/ReST-GI/results/coflo180; PY=external/8dna26/.venv-cu128/Scripts/python.exe; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI COFLO158_PATHS=2 COFLO158_BUDGET=256
if [ "$1" = "inside" ]; then
  for s in original pillars floor; do $PY results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo180/held.py $s $O/held_$s.npz > $O/held_$s.log 2>&1 < /dev/null; echo "exit $?" >> $O/held_$s.log; done; exit 0
fi
for s in original pillars floor; do [ -f $O/light_$s.npz ] || { $PY results/coflo150a/capped.py 12 C:/Projects/ReST-GI/experiments/coflo180/light.py $s $O/light_$s.npz > $O/light_$s.log 2>&1 < /dev/null; echo "exit $?" >> $O/light_$s.log; }; done &
bash results/coflo150a/gpu.sh -t 500 bash experiments/coflo180/run.sh inside
wait
