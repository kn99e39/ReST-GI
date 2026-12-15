#!/usr/bin/env bash
# Owner instruction 2026-12-15 ("다 끝나면 종료해"): shut the PC down once the local->63 backup, the 69->70 archive and the
# WL132 Amendment 4 Phase A V2 chain have finished. If a job never reaches its end status, the PC stays on (safe default).
# The WL132 phase-2 waiter is not waited for (69 training runs on its own; relaunch chain132_phase2.sh after restart).
cd /c/Projects/ReST-GI
LOG=results/cleanup_local_20261215/shutdown.log
echo "$(date -Is) waiting for backup63 COPIED, A4 V2 DONE (archive69 runs on 69)" >> $LOG
# 2026-12-15 08:50: the 69->70 archive now runs on LabServer69 itself (direct Tailscale), so it no longer needs the PC.
until grep -q "^COPIED" results/cleanup_local_20261215/backup.status 2>/dev/null \
   && grep -q "^DONE" results/int132/amendment4/phaseA/v2/chain.status 2>/dev/null; do sleep 120; done
{ echo "$(date -Is) all done:"; cat results/cleanup_local_20261215/backup.status results/int132/amendment4/phaseA/v2/chain.status; } >> $LOG
echo "$(date -Is) shutdown /s /t 120" >> $LOG
MSYS_NO_PATHCONV=1 shutdown.exe /s /t 120 /c "ReST-GI: backup/archive jobs finished (owner instruction)" >> $LOG 2>&1
