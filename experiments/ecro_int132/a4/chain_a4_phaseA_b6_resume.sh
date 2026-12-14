#!/usr/bin/env bash
# WL132 Amendment 4 Phase A (diagnostic): resume of chain_a4_phaseA_b6.sh after its process was killed at ~01:37
# (the owner accidentally closed the visible console window of the WMI-launched chain). ID_A2 was running and is
# incomplete: its partial output is kept as ID_A2_killed. Runs the three launches not yet completed, in the original
# order, with identical commands. Waits until the GPU is free of other jobs (another session uses the 5080).
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseA/b6
PY=$R/external/8dna26/.venv-cu128/Scripts/python.exe
export D01_LOOP_RECORD=0 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
ST=$O/chain.status; LOG=$O/chain.log
[ -d $O/ID_A2 ] && [ ! -e $O/ID_A2_killed ] && mv $O/ID_A2 $O/ID_A2_killed && mv $O/ID_A2.log $O/ID_A2_killed.log 2>/dev/null
echo "$(date -Is) RESUME phase A B6 (HEAD $(git rev-parse HEAD)); ID_A2 killed at ~01:37 kept as ID_A2_killed" >> $LOG
echo "WAITING_GPU $(date -Is)" > $ST
while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${m:-99999}" -lt 2500 ] && break; sleep 60; done
echo "$(date -Is) GPU free (${m} MiB used)" >> $LOG
go() { local lab=$1; shift; local t0; t0=$(date -Is); echo "RUNNING $lab $t0" > $ST
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; }
P=experiments/ecro_int132/a4/a4_b6_probe.py
go ID_A2 "$PY" -B $P --mode I --out $O/ID_A2 --det
go I_A4  "$PY" -B $P --mode I --out $O/I_A4
go H_A3  "$PY" -B $P --mode H --out $O/H_A3
echo "DONE $(date -Is)" > $ST; echo "$(date -Is) DONE" >> $LOG
