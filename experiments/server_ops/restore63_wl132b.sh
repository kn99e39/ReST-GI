#!/usr/bin/env bash
# Second WL132 restore from LabServer63 (2026-12-15 16:05): render126d SSS-view inputs (D115 refs, WL114 Stage B streams).
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
T=results/cleanup_local_20261215; S=$T/restore2_20261215.status; L=$T/restore2_20261215.log
echo "RUNNING $(date -Is)" > $S
ssh LabServer63 'cd ~/restgi_local_backup_20261215 && tar cf - results/ecro_sr115/primary/refs results/ecro_fd114/primary/stageB' < /dev/null | tar xf -
echo "$(date -Is) sent rc=${PIPESTATUS[0]}/${PIPESTATUS[1]}" >> $L
if sha256sum -c --quiet $T/restore2_20261215.sha256 < /dev/null > $T/restore2_check.txt 2>&1; then
  echo "RESTORE_VERIFIED $(date -Is) $(wc -l < $T/restore2_20261215.sha256) files" > $S
else echo "FAILED $(date -Is)" > $S; fi
