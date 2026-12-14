#!/usr/bin/env bash
# Owner decision 2026-12-15: copy closed-batch local results to LabServer63 (plan results/cleanup_local_20261215/plan.json).
# Waits for the WL132 data hand-off to 69 (shared uplink), then 2 parallel workers. Copies and verifies only; deletes nothing.
set -uo pipefail
cd /c/Projects/ReST-GI; L=results/cleanup_local_20261215; ST=$L/backup.status
echo "WAITING_XFER132 $(date -Is)" > $ST
# (no wait: independent of the WL132 hand-off, owner 2026-12-15)
python -c "import json;print('\n'.join(json.load(open('$L/plan.json'))['move_dirs']))" | tr -d '\r' > $L/list.txt
echo "RUNNING $(date -Is) $(wc -l < $L/list.txt) dirs" > $ST
xargs -P2 -n1 bash experiments/server_ops/backup63_one.sh < $L/list.txt
echo "COPIED $(date -Is) verified $(wc -l < $L/verified.lst 2>/dev/null || echo 0) failed $(wc -l < $L/failed.lst 2>/dev/null || echo 0)" > $ST
