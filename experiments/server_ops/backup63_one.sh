#!/usr/bin/env bash
# Owner decision 2026-12-15: back up one local closed-batch results directory to LabServer63 (copy + sha256 verify on 63).
# Local removal is a separate step (backup63_prune.sh) and keeps the plan's keep_local paths.
set -uo pipefail
d="$1"; R=/c/Projects/ReST-GI; cd "$R" || exit 2
H=LabServer63; DST=restgi_local_backup_20261215
L=results/cleanup_local_20261215; n=$(echo "$d" | tr '/' '_')
log() { echo "$(date -Is) $d $*" >> $L/backup.log; }
case "$d" in results/?*) ;; *) log REFUSED; exit 2;; esac
if [ ! -e "$d" ] && grep -qx "$d" $L/verified.lst 2>/dev/null; then log "already verified and pruned"; exit 0; fi
log start
find "$d" -type f -print0 | sort -z | xargs -0 -r sha256sum > $L/man_$n.sha256 || { log "FAILED manifest"; exit 1; }
for attempt in 1 2; do
  t0=$(date +%s)
  tar cf - "$d" | ssh $H "mkdir -p ~/$DST && cd ~/$DST && tar xf - 2>/dev/null"
  scp -q $L/man_$n.sha256 $H:$DST/.man_$n.sha256 || { log "FAILED manifest to 63"; exit 1; }
  if ssh $H "cd ~/$DST && sha256sum -c --quiet .man_$n.sha256 > .verify_$n.log 2>&1"; then
    log "verified on 63 ($(wc -l < $L/man_$n.sha256) files, attempt $attempt, $(( $(date +%s) - t0 )) s)"
    echo "$d" >> $L/verified.lst
    # local prune: only files listed in the verified manifest, never a keep_local path (plan.json)
    python - "$L/man_$n.sha256" "$L/plan.json" "$L/pruned_$n.lst" <<'PY'
import json, os, sys
man, plan, out = sys.argv[1:4]
keep = json.load(open(plan))['keep_local']
done = []
for line in open(man, encoding='utf-8'):
    p = line.rstrip('\n').split(None, 1)[1].lstrip('*')
    if any(p == k or p.startswith(k + '/') for k in keep):
        continue
    if os.path.isfile(p):
        os.remove(p); done.append(p)
open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(done) + '\n')
PY
    find "$d" -type d -empty -delete 2>/dev/null
    log "pruned locally ($(grep -c . $L/pruned_$n.lst) files; keep_local paths kept)"; exit 0
  fi
  log "verify failed (attempt $attempt)"
done
echo "$d" >> $L/failed.lst; log FAILED; exit 1
