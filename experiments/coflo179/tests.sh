#!/bin/bash
# tests.sh LOG ROOT FILE..: test files of ROOT/tests (names without .py), each in a process of its own through the GPU lock and under a bound on its memory, with the package coflo of ROOT; one line a file in LOG.
# ROOT is this working tree for the code of worklog 179, and a tree at the commit before it to show that the new test fails there.
W=$(cd "$(dirname "$0")/../.." && pwd -W); M=C:/Projects/ReST-GI; L=$1; R=$2; shift 2; : > $L
export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH=$R
for f in "$@"; do
  bash $M/results/coflo150a/gpu.sh -t 600 $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 $W/experiments/coflo179/one_test.py $R $f 2>/dev/null | grep "tests, \|not passed\|not loaded" >> $L || echo "$f: ended without a result" >> $L
done; echo "end $(date +%T)" >> $L
