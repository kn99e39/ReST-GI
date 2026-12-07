#!/bin/bash
# WL119B (D01B) development only (never evidence): with the final code tree this script lives in,
#   1. resume a completed development root (chain_b.sh on the same ROOT and SCALE: every stage re-plans, every job skips its existing
#      output, every analysis and the verdicts re-run with this code) -> ALLDONE expected;
#   2. the reviewer figures of that root (fig_b.py -> ROOT/figs);
#   3. the frozen protocol from this tree's code (protocol/make_protocol_b.py -> OUTDIR/d01b.json).
#   bash devresume_b.sh DEVROOT SCALE OUTDIR
set -o pipefail
R=$1; S=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
LOG=$OUT/devresume.log
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cd "$HERE"
log "START root=$R scale=$S commit=$(cat ../../COMMIT 2>/dev/null || echo none)"
cp "$R/verdicts.json" "$OUT/verdicts_before_resume.json" 2>/dev/null || true
if bash chain_b.sh "$R" "$S" 1; then log "resume chain exit 0"; else log "resume chain exit nonzero"; fi
log "markers: $(ls "$R" | grep -E 'ALLDONE|FAILED|STOP_' | tr '\n' ' ')"
if D01_VARIANT=cuda_ad_rgb $PY fig_b.py "$R" "$R/figs" > "$OUT/fig.out" 2>&1; then log "figures ok: $(ls "$R/figs" | wc -l) files"; else log "figures FAILED"; fi
if D01_VARIANT=cuda_ad_rgb $PY protocol/make_protocol_b.py "$HERE" "$OUT/d01b.json" > "$OUT/protocol.out" 2>&1; then
  log "protocol ok: $(tail -1 "$OUT/protocol.out")"
else
  log "protocol FAILED (see $OUT/protocol.out)"
fi
log DEVRESUMEDONE
touch "$OUT/DEVRESUMEDONE"
