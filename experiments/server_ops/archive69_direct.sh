#!/usr/bin/env bash
# Runs ON LabServer69 (detached): move closed-batch ReST-GI dirs from ~/ to vislab70 /ssd/nd/restgi_from69/ directly over
# Tailscale SSH (no PC relay; owner 2026-12-15). Per dir: sha256 manifest on 69 -> tar | ssh 70 -> sha256sum -c on 70 ->
# rm -rf on 69 only after verification. 3 workers. Continues the PC-relayed run (done.lst carried over).
set -uo pipefail
cd ~ || exit 2
A=~/cleanup69/archive; mkdir -p $A
H70=nd@100.115.109.101; DST=/ssd/nd/restgi_from69
one() {
  d="$1"; log() { echo "$(date -Is) $d $*" >> $A/archive.log; }
  case "$d" in ""|/*|*..*|rest_int132*|rest_dyn101*) log REFUSED; return 2;; esac
  grep -qx "$d" $A/done.lst 2>/dev/null && { log "already done"; return 0; }
  [ -e "$d" ] || { log "missing on 69"; return 1; }
  log start
  find "$d" -type f -print0 | sort -z | xargs -0 -r sha256sum > $A/man_$d.sha256 || { log "FAILED manifest"; return 1; }
  for attempt in 1 2; do
    t0=$(date +%s)
    tar cf - "$d" | ssh -o BatchMode=yes $H70 "mkdir -p $DST && cd $DST && tar xf - 2>/dev/null"
    scp -q -o BatchMode=yes $A/man_$d.sha256 $H70:$DST/.man_$d.sha256 || { log "FAILED manifest to 70"; return 1; }
    if [ ! -s $A/man_$d.sha256 ]; then v="test -d '$d'"; else v="sha256sum -c --quiet .man_$d.sha256 > .verify_$d.log 2>&1"; fi
    if ssh -o BatchMode=yes $H70 "cd $DST && $v"; then
      log "verified on 70 ($(grep -c . $A/man_$d.sha256) files, attempt $attempt, $(( $(date +%s) - t0 )) s)"
      rm -rf -- "$d" && log "removed from 69" || log "FAILED remove on 69"
      echo "$d" >> $A/done.lst; return 0
    fi
    log "verify failed (attempt $attempt)"
  done
  echo "$d" >> $A/failed.lst; log "FAILED: kept on 69"; return 1
}
export -f one; export A H70 DST
echo "RUNNING $(date -Is)" > $A/archive.status
du -s rest_* ReST-GI 2>/dev/null | grep -v -E "\srest_(int132|dyn101)$" | sort -rn | cut -f2 > $A/list.txt
xargs -P3 -I{} bash -c 'one "$@"' _ {} < $A/list.txt
echo "DONE $(date -Is) done $(grep -c . $A/done.lst) failed $(grep -c . $A/failed.lst 2>/dev/null || echo 0)" > $A/archive.status
