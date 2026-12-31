#!/bin/bash
# main_lr3.sh [stage ..]: as main.sh, for the living room (C:/Projects/Baseline_Benchmark/lr3m, the mended scene; LR3ROOT: another folder). Stages: references guides quality film time denoise
P=/c/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe; G=/c/Projects/ReST-GI/results/coflo150a/gpu.sh; R=${LR3ROOT:-C:/Projects/Baseline_Benchmark/lr3m}; export PYTHONUTF8=1 BENCH_ROOT=$R
cd "$(dirname "$0")" || exit 1
K="0 4 8 12 16 20 24 28 32 36 40 44"
say() { echo "$(date '+%F %T') $*"; }
for stage in ${*:-references guides quality film time denoise}; do
  say "$stage begins"
  case $stage in
    references) for m in m1 m2; do bash $G -t 1800 $P reference.py $R lr3 c1 $m 16384 $K 2>&1 | grep --line-buffered -v Warn; done;;
    guides) bash $G -t 600 $P reference.py $R lr3 c1 m1 0 $(seq 0 47) 2>&1 | grep -v Warn;;
    quality|film|time) $P bench.py $R/plan_main.jsonl $stage; [ -f $R/plan_restir_main.jsonl ] && $P bench.py $R/plan_restir_main.jsonl $stage;;
    denoise) bash $G -t 1800 $P denoise.py $R lr3 own dev quality choose 2>&1 | grep -v Warn; for m in m1 m2; do bash $G -t 1800 $P denoise.py $R lr3 c1 $m quality film 2>&1 | grep -v Warn; done; bash $G -t 300 $P denoise.py $R time 2>&1 | grep -v Warn;;
  esac
  say "$stage ends"
done
