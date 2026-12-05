#!/bin/bash
# WL119B (D01B) development only (never evidence): smoke test of the conditional Stage E fit paths that a development chain does not
# reach (orcF, orcFG, orcXs, excg, orcg, O fullG; 400 steps each) and of checkpoint / resume (a 10000-step S full fit killed after its
# 5000-step checkpoint and restarted), on the inputs of a completed development root DEV (A / B / C linked read-only, E inputs copied).
#   bash devfit_b.sh DEV R
set -E -o pipefail
DEV=$1; R=$2
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/NeuralShaderDemo/external/8dna26/.venv/bin/python
mkdir -p "$R/E"
LOG=$R/devfit.log
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
trap 'log "FAILED at line $LINENO"; echo "line $LINENO" > "$R/FAILED"; exit 1' ERR
rm -f "$R/FAILED" "$R/DEVFITDONE"
for d in A B C; do ln -sfn "$DEV/$d" "$R/$d"; done
ln -sfn /home/nd/rest_d01/primary "$R/wl119a"
cp -n "$DEV"/E/state_*.npz "$DEV"/E/f2o_*.npz "$DEV"/E/r2o_*.npz "$R/E/" 2>/dev/null || true
cd "$HERE"
export D01_VARIANT=cuda_ad_rgb OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log "START dev=$DEV"
for arm in orcF orcFG orcXs excg orcg; do
  t0=$(date +%s); $PY fit_b.py "$R" fit S $arm 1 400 >> "$LOG" 2>&1; log "fit S $arm 400 ok s=$(( $(date +%s) - t0 ))"
done
t0=$(date +%s); $PY fit_b.py "$R" fit O fullG 1 400 >> "$LOG" 2>&1; log "fit O fullG 400 ok s=$(( $(date +%s) - t0 ))"
# checkpoint / resume: kill the 10000-step fit once its 5000-step checkpoint exists, then restart it
$PY fit_b.py "$R" fit S full 1 10000 >> "$LOG" 2>&1 &
FP=$!
until [ -e "$R/E/ckpt_S_full_s1_k10.pt" ] || ! kill -0 $FP 2>/dev/null; do sleep 2; done
kill $FP 2>/dev/null || true; wait $FP 2>/dev/null || true
log "killed after checkpoint: $(ls -la "$R/E/ckpt_S_full_s1_k10.pt" 2>&1 | cut -c1-120)"
test ! -e "$R/E/fit_S_full_s1_k10.json"
$PY fit_b.py "$R" fit S full 1 10000 >> "$LOG" 2>&1
$PY -c "
import json
r = json.load(open('$R/E/fit_S_full_s1_k10.json'))
lg = r.get('log') or []
print('resume: log steps', [x['step'] for x in lg][:3], '...', [x['step'] for x in lg][-3:], 'elapsed', [x['s'] for x in lg][-1:], 'keys', sorted(r)[:12])
assert [x['step'] for x in lg] == list(range(1000, 10001, 1000)), 'log steps not continuous after resume'
" >> "$LOG" 2>&1
log DEVFITDONE
touch "$R/DEVFITDONE"
