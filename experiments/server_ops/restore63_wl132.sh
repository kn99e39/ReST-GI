#!/usr/bin/env bash
# Restores WL132 inputs moved to LabServer63 by the 2026-12-15 local cleanup (render126d WL125 inputs, eval132_lr3 masks)
# and verifies them against the move manifests. fs125b is re-sent only if its verification fails.
set -uo pipefail
R=C:/Projects/ReST-GI; cd "$R" || exit 2
T=results/cleanup_local_20261215; S=$T/restore_20261215.status; L=$T/restore_20261215.log
B='cd ~/restgi_local_backup_20261215 &&'
echo "RUNNING $(date -Is)" > $S
cat $T/man_results_{fs125b,fsr124,fc125a,ibft125}.sha256 > $T/restore_20261215.sha256
grep ' \*results/ecro_fd114/primary/stageA/' $T/man_results_ecro_fd114.sha256 >> $T/restore_20261215.sha256
send() { echo "$(date -Is) send $*" >> $L; ssh LabServer63 "$B tar cf - $*" | tar xf - ; echo "$(date -Is) sent rc=${PIPESTATUS[0]}/${PIPESTATUS[1]}" >> $L; }
send results/fsr124 results/fc125a results/ibft125 results/ecro_fd114/primary/stageA
for try in 1 2; do
  if sha256sum -c --quiet $T/restore_20261215.sha256 < /dev/null > $T/restore_check.txt 2>&1; then
    echo "RESTORE_VERIFIED $(date -Is) $(wc -l < $T/restore_20261215.sha256) files" > $S; echo "$(date -Is) verified" >> $L; exit 0; fi
  bad=$(grep -oE '^results/[a-z0-9_]+' $T/restore_check.txt | sort -u | tr '\n' ' ')
  echo "$(date -Is) check failed (try $try): $bad" >> $L
  [ -n "$bad" ] && send $bad
done
echo "FAILED $(date -Is)" > $S; exit 1
