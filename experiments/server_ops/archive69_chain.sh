#!/usr/bin/env bash
# Owner decision 2026-12-15: move the remaining closed-batch ReST-GI directories of LabServer69 to vislab70 /ssd.
# Waits for the WL132 data transfer to 69 to finish (shared PC link), then 3 parallel workers (archive69_one.sh).
set -uo pipefail
cd /c/Projects/ReST-GI
L=results/cleanup69_20261215/archive; mkdir -p $L
ST=$L/archive.status
echo "WAITING_XFER132 $(date -Is)" > $ST
# (no wait: independent of the WL132 hand-off, owner 2026-12-15)
echo "$(date -Is) BEGIN (xfer69: $(cat results/int132/primary/xfer69.status))" >> $L/archive.log
ssh LabServer69 'cd ~ && du -s rest_* ReST-GI 2>/dev/null | grep -v -E "\srest_(int132|dyn101)$" | sort -rn | cut -f2' > $L/list.txt
echo "RUNNING $(date -Is) $(wc -l < $L/list.txt) dirs" > $ST
xargs -P3 -n1 bash experiments/server_ops/archive69_one.sh < $L/list.txt
echo "DONE $(date -Is) done $(wc -l < $L/done.lst 2>/dev/null || echo 0) failed $(wc -l < $L/failed.lst 2>/dev/null || echo 0)" > $ST
echo "$(date -Is) END" >> $L/archive.log
