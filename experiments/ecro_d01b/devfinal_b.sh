#!/bin/bash
# WL119B (D01B) development only (never evidence): the final pre-freeze verification as ONE detached chain:
#   1. devfit_b.sh  conditional Stage E fit paths + checkpoint / resume (on the inputs of an earlier development root)
#   2. dev_repro_b.py  exact reproduction of the WL119A camera decomposition (S, R at V0; WL119A seeds; two launches)
#   3. chain_b.sh  the complete chain at SCALE 16 (development; every control-flow path of the frozen chain that a development run reaches)
# Each step logs to its own root; the chain step runs even if an earlier step failed (its marker is recorded).
#   bash devfinal_b.sh OLDDEVROOT TAG
set -o pipefail
OLD=$1; TAG=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
B=~/rest_d01b
LOG=$B/devfinal_$TAG.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HERE"
log "START tag=$TAG commit=$(cat ../../COMMIT 2>/dev/null || echo none)"
if bash devfit_b.sh "$OLD" "$B/devfit_$TAG"; then log "devfit ok"; else log "devfit FAILED (see $B/devfit_$TAG/devfit.log)"; fi
mkdir -p "$B/devrepro_$TAG"
if D01_VARIANT=cuda_ad_rgb $PY dev_repro_b.py "$B/devrepro_$TAG/repro.json" > "$B/devrepro_$TAG/out.txt" 2>&1; then
  log "repro: $(tail -1 "$B/devrepro_$TAG/out.txt")"
else
  log "repro FAILED (see $B/devrepro_$TAG/out.txt)"
fi
mkdir -p "$B/devchain_$TAG"
ln -sfn /home/nd/rest_d01/primary "$B/devchain_$TAG/wl119a"
if bash chain_b.sh "$B/devchain_$TAG" 16 1; then log "chain exit 0"; else log "chain exit nonzero"; fi
log "markers: $(ls "$B/devchain_$TAG" | grep -E 'ALLDONE|FAILED|STOP_' | tr '\n' ' ')"
log DEVFINALDONE
touch "$B/DEVFINALDONE_$TAG"
