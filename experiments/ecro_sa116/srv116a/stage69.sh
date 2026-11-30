#!/usr/bin/env bash
# WL116A pre-staging to LabServer69 (execution only; owner request 2026-11-30: move WL116A off the personal PC when a lab GPU is idle).
# Copies the code (git archive HEAD) and the read-only inputs to ~/rest_sa116a/repo on LabServer69; resumable per directory; then
# verifies sha256 of the WL116 n = 64 joint constructions and captures against the local copies.
# Usage (Git Bash, detached): bash srv116a/stage69.sh
set -u
REPO=/c/Projects/ReST-GI; H=LabServer69; R='~/rest_sa116a'
LOG=$REPO/results/ecro_sa116a/stage69.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$REPO" || exit 1
say "STAGE69 START $(git rev-parse --short HEAD)"
ssh -o BatchMode=yes $H "mkdir -p $R/repo" || { say "FAILED ssh"; exit 1; }
git -c core.autocrlf=false archive HEAD | ssh -o BatchMode=yes $H "tar -xf - -C $R/repo" || { say "FAILED code"; exit 1; }
say "code $(git rev-parse --short HEAD)"
for d in results/ecro_material100 results/ecro_fd114/design results/ecro_sa116/dev/tests results/ecro_sa116/primary/stageD \
         results/ecro_sa116/primary/local_stageA_conJ_digest.json results/ecro_sss113/probe results/ecro_sss113/dev \
         results/ecro_sa116/vislab70 results/ecro_sa116/primary/stageA/capture results/ecro_sa116/primary/stageA/conJ \
         results/ecro_sr115/primary results/ecro_sss113/primary results/ecro_fd114/primary; do
  m=".staged_$(echo "$d" | tr '/.' '__')"
  ssh -o BatchMode=yes $H "test -e $R/$m" && continue
  t0=$(date +%s)
  tar -cf - "$d" | ssh -o BatchMode=yes $H "tar -xf - -C $R/repo && touch $R/$m" || { say "FAILED $d"; exit 1; }
  say "staged $d $(du -sh "$d" | cut -f1) in $(( $(date +%s) - t0 )) s"
done
# verification of the large WL116 inputs
for d in results/ecro_sa116/primary/stageA/conJ results/ecro_sa116/primary/stageA/capture; do
  (cd "$d" && find . -type f | sort | xargs sha256sum) > "$LOG.local.sha"
  ssh -o BatchMode=yes $H "cd $R/repo/$d && find . -type f | sort | xargs sha256sum" > "$LOG.remote.sha"
  if cmp -s "$LOG.local.sha" "$LOG.remote.sha"; then say "verified $d ($(wc -l < "$LOG.local.sha") files)"; else say "FAILED verify $d"; exit 1; fi
done
rm -f "$LOG.local.sha" "$LOG.remote.sha"
say "STAGE69 DONE"
