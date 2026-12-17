#!/usr/bin/env bash
# Waits until the WL125 inputs of render126d are restored from LabServer63 and sha256-verified
# (results/cleanup_local_20261215/restore_20261215.status = RESTORE_VERIFIED ...), then runs the frozen
# Amendment 4 Phase B chain. Gives up after 12 h (status file says so).
R=C:/Projects/ReST-GI; cd "$R" || exit 2
O=results/int132/amendment4/phaseB; mkdir -p $O
S=results/cleanup_local_20261215/restore_20261215.status
echo "WAITING_RESTORE $(date -Is)" > $O/chain.status
for i in $(seq 1 720); do grep -q '^RESTORE_VERIFIED' $S 2>/dev/null && break; sleep 60; done
grep -q '^RESTORE_VERIFIED' $S 2>/dev/null || { echo "GAVE_UP_RESTORE $(date -Is)" > $O/chain.status; exit 5; }
exec bash experiments/ecro_int132/a4/chain_a4_phaseB.sh
