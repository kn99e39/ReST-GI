#!/usr/bin/env bash
# WL132 Amendment 4 Phase B, execution fix (no rule change): the 6 historical-driver launches (H_B1-4, HD_B1-2) of
# chain_a4_phaseB.sh failed on the SSS views (FileNotFoundError results/ecro_sr115/primary/refs/ref_N5_W0_0.npz: the
# render126d SSS inputs had been moved to LabServer63 by the 2026-12-15 local cleanup). The I / ID launches and the V2
# steps completed and are kept. This script waits for the second restore (sr115 refs + fd114 Stage B streams), checks the
# three SSS views once with the H driver (dev directory, not evidence), keeps the failed launch folders as *_failed_inputs,
# reruns the 6 launches with the identical commands, then the frozen analysis and verdict. Disclosed in worklog 132.
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseB; B=$O/b6
ST=$O/chain.status; LOG=$O/chain.log
LEG=$R/external/8dna26/.venv-cu128/Scripts/python.exe
SYS=python
export D01_LOOP_RECORD=0 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
A4=experiments/ecro_int132/a4
S2=results/cleanup_local_20261215/restore2_20261215.status
echo "WAITING_RESTORE2 $(date -Is)" > $ST
for i in $(seq 1 240); do grep -q '^RESTORE_VERIFIED' $S2 2>/dev/null && break; grep -q '^FAILED' $S2 2>/dev/null && break; sleep 30; done
grep -q '^RESTORE_VERIFIED' $S2 || { echo "STOPPED_RESTORE2 $(date -Is)" > $ST; echo "$(date -Is) resume stopped: restore2 not verified" >> $LOG; exit 5; }
echo "$(date -Is) RESUME phase B H/HD launches (HEAD $(git rev-parse HEAD)); restore2 verified" >> $LOG
go() { local lab=$1; shift; local t0; t0=$(date -Is); echo "RUNNING $lab $t0" > $ST
  "$@" > $O/$lab.log 2>&1; local rc=$?; printf '%s\t%s\t%s\t%s\n' "$lab" "$rc" "$t0" "$(date -Is)" >> $O/steps.tsv; echo "$(date -Is) $lab rc=$rc" >> $LOG; return $rc; }
while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${m:-99999}" -lt 2500 ] && break; sleep 30; done
P=$A4/a4_b6_probe.py
D=results/int132/amendment4/dev/H_sss_check
rm -rf $D
go dev_H_sss_check "$LEG" -B $P --mode H --views N5_W0 N5_W2 N7_W0 --out $D || { echo "STOPPED_SSS_CHECK $(date -Is)" > $ST; exit 6; }
for L in H_B1 H_B2 H_B3 H_B4 HD_B1 HD_B2; do
  [ -d $B/$L ] && [ ! -e $B/${L}_failed_inputs ] && mv $B/$L $B/${L}_failed_inputs && mv $O/$L.log $O/${L}_failed_inputs.log
done
go H_B1  "$LEG" -B $P --mode H --out $B/H_B1
go HD_B1 "$LEG" -B $P --mode H --det --out $B/HD_B1
go H_B2  "$LEG" -B $P --mode H --out $B/H_B2
go H_B3  "$LEG" -B $P --mode H --out $B/H_B3
go HD_B2 "$LEG" -B $P --mode H --det --out $B/HD_B2
go H_B4  "$LEG" -B $P --mode H --out $B/H_B4
go b6_analyze "$SYS" -B $A4/a4_b6_analyze.py --launches $B/H_B1 $B/H_B2 $B/H_B3 $B/H_B4 $B/I_B1 $B/I_B2 $B/I_B3 $B/I_B4 $B/HD_B1 $B/HD_B2 $B/ID_B1 $B/ID_B2 --out $O/b6/analysis_phaseB.json
go verdict "$SYS" -B $A4/a4_verdict132.py --b6 $O/b6/analysis_phaseB.json --v2-sc $O/v2/ztest_confirm.json --v2-inj $O/v2/ztest_confirm_bias0p01.json --v2-nat $O/v2/native_confirm.json --out $O/verdict_a4.json
echo "DONE $(date -Is)" > $ST; echo "$(date -Is) DONE (resume)" >> $LOG
