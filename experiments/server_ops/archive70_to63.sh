#!/usr/bin/env bash
# Runs ON vislab70 (detached). Owner order 2026-12-21: move ReST-GI files on 70 that are no longer used and are kept
# only as an archive to LabServer63, then delete them on 70. Direct 70 -> 63 over Tailscale SSH (no PC relay).
# Per item: sha256 manifest on 70 -> tar | ssh 63 -> sha256sum -c on 63 -> rm -rf on 70 only after verification.
# Kept on 70 (in use as run environments): rest_dyn101, NeuralShaderDemo, the WL127 copy set (rest_mis127, rest_mis127a,
# rest_learn118d, rest_high118e, rest_mis118j, rest_mis118k, bmw27_scenes, toolchains).
set -uo pipefail
A=~/cleanup70; mkdir -p $A
H63=nd@100.103.6.13; DST=restgi_from70_20261221
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=30"
# item = "<source path on 70>|<name under ~/$DST on 63>"
{
  for d in $(cd /ssd/nd/restgi_from69 && du -s -- */ 2>/dev/null | sort -rn | cut -f2 | tr -d /); do
    echo "/ssd/nd/restgi_from69/$d|ssd_restgi_from69/$d"
  done
  echo "/ssd/nd/rest_sss101a|ssd_rest_sss101a"
  echo "/home/nd/rest_sss101a|home_rest_sss101a"
  echo "/ssd/nd/rest_xdt|ssd_rest_xdt"
  echo "/home/nd/rest_xdt|home_rest_xdt"
  echo "/home/nd/rest_mis127a_dev|home_rest_mis127a_dev"
  echo "/home/nd/rest_mis127_dev70|home_rest_mis127_dev70"
} > $A/list.txt
one() {
  src="${1%%|*}"; name="${1#*|}"; tag=$(echo "$name" | tr '/' '_')
  log() { echo "$(date -Is) $name $*" >> $A/archive.log; }
  case "$src" in /ssd/nd/restgi_from69/rest_*|/ssd/nd/restgi_from69/ReST-GI|/ssd/nd/rest_sss101a|/home/nd/rest_sss101a|\
    /ssd/nd/rest_xdt|/home/nd/rest_xdt|/home/nd/rest_mis127a_dev|/home/nd/rest_mis127_dev70) ;; *) log REFUSED; return 2;; esac
  case "$src" in *..*) log REFUSED; return 2;; esac
  grep -qx "$name" $A/done.lst 2>/dev/null && { log "already done"; return 0; }
  [ -d "$src" ] || { log "missing on 70"; return 1; }
  parent=$(dirname "$src"); base=$(basename "$src"); rparent=$(dirname "$name")
  log start
  (cd "$parent" && find "$base" -type f -print0 | sort -z | xargs -0 -r sha256sum) > $A/man_$tag.sha256 \
    || { log "FAILED manifest"; return 1; }
  for attempt in 1 2; do
    t0=$(date +%s)
    # stream under the source basename, then rename to the target name on 63
    (cd "$parent" && tar cf - "$base") | $SSH $H63 "mkdir -p ~/$DST/.in_$tag && cd ~/$DST/.in_$tag && tar xf - 2>/dev/null"
    scp -q -o BatchMode=yes $A/man_$tag.sha256 $H63:$DST/.man_$tag.sha256 || { log "FAILED manifest to 63"; return 1; }
    if [ ! -s $A/man_$tag.sha256 ]; then v="test -d '.in_$tag/$base'"
    else v="cd .in_$tag && nice -n 19 ionice -c3 sha256sum -c --quiet ../.man_$tag.sha256 > ../.verify_$tag.log 2>&1"; fi
    if $SSH $H63 "cd ~/$DST && ( $v )"; then
      if $SSH $H63 "cd ~/$DST && mkdir -p '$rparent' && [ ! -e '$name' ] && mv '.in_$tag/$base' '$name' && rmdir '.in_$tag'"; then
        log "verified on 63 ($(grep -c . $A/man_$tag.sha256) files, attempt $attempt, $(( $(date +%s) - t0 )) s)"
        rm -rf -- "$src" && log "removed from 70" || log "FAILED remove on 70"
        echo "$name" >> $A/done.lst; return 0
      fi
      log "FAILED rename on 63 (target exists?)"; echo "$name" >> $A/failed.lst; return 1
    fi
    log "verify failed (attempt $attempt): $($SSH $H63 "tail -2 ~/$DST/.verify_$tag.log 2>/dev/null" | tr '\n' ' ')"
    $SSH $H63 "rm -rf ~/$DST/.in_$tag"
  done
  echo "$name" >> $A/failed.lst; log "FAILED: kept on 70"; return 1
}
export -f one; export A H63 DST SSH
echo "RUNNING $(date -Is) items $(grep -c . $A/list.txt)" > $A/archive.status
xargs -P2 -d '\n' -I{} bash -c 'one "$@"' _ {} < $A/list.txt
# top-level 69-era manifests and verify logs of restgi_from69 (dotfiles), then the emptied directory itself
if [ -d /ssd/nd/restgi_from69 ] && [ -z "$(find /ssd/nd/restgi_from69 -mindepth 1 -maxdepth 1 -type d)" ]; then
  if (cd /ssd/nd && tar cf - restgi_from69) | $SSH $H63 "mkdir -p ~/$DST/ssd_restgi_from69_meta && cd ~/$DST/ssd_restgi_from69_meta && tar xf -" \
     && n70=$(find /ssd/nd/restgi_from69 -type f | wc -l) \
     && n63=$($SSH $H63 "find ~/$DST/ssd_restgi_from69_meta -type f | wc -l") && [ "$n70" = "$n63" ]; then
    rm -rf /ssd/nd/restgi_from69 && echo "$(date -Is) restgi_from69 meta ($n70 files) copied, directory removed from 70" >> $A/archive.log
  else echo "$(date -Is) restgi_from69 meta copy FAILED: kept on 70" >> $A/archive.log; fi
fi
echo "DONE $(date -Is) done $(grep -c . $A/done.lst 2>/dev/null || echo 0) failed $(grep -c . $A/failed.lst 2>/dev/null || echo 0) of $(grep -c . $A/list.txt)" > $A/archive.status
