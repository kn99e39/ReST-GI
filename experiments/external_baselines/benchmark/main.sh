#!/bin/bash
# main.sh [stage ..]: the sealed part of the benchmark, one stage after another, alone on the card. Every stage keeps what is finished, so the script can be started again. Stages: references guides quality film time denoise
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=C:/Projects/Baseline_Benchmark; export PYTHONUTF8=1
cd "$(dirname "$0")" || exit 1
SCENES="dining ship pillars floor"; K="0 4 8 12 16 20 24 28 32 36 40 44"
say() { echo "$(date '+%F %T') $*"; }
for stage in ${*:-references guides quality film time denoise}; do
  say "$stage begins"
  case $stage in
    references) for m in m1 m2; do for s in $SCENES; do bash $G -t 1800 $P reference.py $R $s c1 $m 16384 $K 2>&1 | grep --line-buffered -v Warn; done; done;;
    guides) for s in $SCENES; do bash $G -t 600 $P reference.py $R $s c1 m1 0 $(seq 0 47) 2>&1 | grep -v Warn; done;;
    quality|film|time) $P bench.py $R/plan_main.jsonl $stage;;
    denoise) for s in $SCENES; do bash $G -t 1800 $P denoise.py $R $s own dev quality choose 2>&1 | grep -v Warn; for m in m1 m2; do bash $G -t 1800 $P denoise.py $R $s c1 $m quality film 2>&1 | grep -v Warn; done; done; bash $G -t 300 $P denoise.py $R time 2>&1 | grep -v Warn;;
  esac
  say "$stage ends"
done
