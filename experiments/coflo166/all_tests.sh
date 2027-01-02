#!/bin/bash
# all_tests.sh LOG [FILE..]: every test file of tests/ (or those named), each in a process of its own through the GPU lock and under a bound on its memory; one line a file in LOG
cd /c/Projects/ReST-GI; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=C:/Projects/ReST-GI; L=$1; shift; : > $L
for f in ${@:-$(ls tests/test_*.py | xargs -n1 basename | sed 's/\.py$//')}; do
  bash results/coflo150a/gpu.sh -t 900 external/8dna26/.venv-cu128/Scripts/python.exe results/coflo150a/capped.py 30 C:/Projects/ReST-GI/experiments/coflo166/all_tests.py $f 2>/dev/null | grep "tests, \|not passed" >> $L || echo "$f: ended without a result" >> $L
done; echo "end $(date +%T)" >> $L
