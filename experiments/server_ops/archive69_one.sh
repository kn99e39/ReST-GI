#!/usr/bin/env bash
# Move one ReST-GI directory from LabServer69 ~/ to vislab70 /ssd/nd/restgi_from69/ (owner decision 2026-12-15):
# sha256 manifest on 69 -> tar stream relayed through the PC -> sha256sum -c on 70 -> only then rm -rf on 69.
set -uo pipefail
d="$1"
H69=LabServer69; H70=nd@100.115.109.101; DST=/ssd/nd/restgi_from69
L=/c/Projects/ReST-GI/results/cleanup69_20261215/archive
log() { echo "$(date -Is) $d $*" >> $L/archive.log; }
case "$d" in ""|/*|*..*|rest_int132*|rest_dyn101*) log "REFUSED"; exit 2;; esac
log "start"
ssh $H69 "cd ~ && find '$d' -type f -print0 | sort -z | xargs -0 -r sha256sum > cleanup69/man_$d.sha256 && wc -l < cleanup69/man_$d.sha256" > $L/n_$d.txt || { log "FAILED manifest"; exit 1; }
scp -q $H69:cleanup69/man_$d.sha256 $L/man_$d.sha256 || { log "FAILED manifest copy"; exit 1; }
for attempt in 1 2; do
  t0=$(date +%s)
  ssh $H69 "cd ~ && tar cf - '$d'" | ssh $H70 "mkdir -p $DST && cd $DST && tar xf - 2>/dev/null"
  scp -q $L/man_$d.sha256 $H70:$DST/.man_$d.sha256 || { log "FAILED manifest to 70"; exit 1; }
  if [ ! -s $L/man_$d.sha256 ]; then vcmd="test -d '$d'"; else vcmd="sha256sum -c --quiet .man_$d.sha256 > .verify_$d.log 2>&1"; fi
  if ssh $H70 "cd $DST && $vcmd"; then
    log "verified on 70 ($(cat $L/n_$d.txt) files, attempt $attempt, $(( $(date +%s) - t0 )) s)"
    ssh $H69 "cd ~ && rm -rf -- '$d'" && log "removed from 69" || log "FAILED remove on 69"
    echo "$d" >> $L/done.lst; exit 0
  fi
  log "verify failed (attempt $attempt): $(ssh $H70 "tail -2 $DST/.verify_$d.log" | tr '\n' ' ')"
done
echo "$d" >> $L/failed.lst; log "FAILED: kept on 69"; exit 1
