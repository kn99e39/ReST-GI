#!/bin/bash
# WL118D Amendment 2 (descriptive only, protocol/amendment2_118d.json): BMW27 / LR3 renders of the Stage A final checkpoints.
set -E -o pipefail
B=$HOME/rest_learn118d; S=$B/repo/experiments/ecro_stab118c; R=$B/results/stageA; E=$R/amd2; mkdir -p $E/bmw_frames
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python; PYT=$HOME/venvs/transgi/bin/python
DB=$HOME/rest_stab118c/bmw/primary/data; DL=$HOME/rest_wl114b/data_lr3/data
BXML=$HOME/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml; BEXP=$HOME/rest_stab118c/bmw/scene_v2/export_bmw118b.json
LXML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
AMD=$HOME/rest_stab118c/results/stageCD/amd1/bmw_frames
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}
log() { echo "$(date -u +%FT%TZ) $*" >> $E/amd2.log; }
fail() { log "FAILED $*"; touch $E/FAILED; exit 1; }
rm -f $E/FAILED
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $E/gpu.log 2>&1 &
GL=$!; trap 'kill $GL 2>/dev/null' EXIT
log "amd2 start commit $(cat $B/repo/COMMIT_AMD2)"
for f in $AMD/reference_cam*_h*.npz $AMD/oracle_cam*_h*.npz $AMD/oracle_table.npz; do ln -sfn $f $E/bmw_frames/$(basename $f); done
( cd $B/repo/experiments/ecro_lr3_114c && WL114C_XML=$LXML $PYT -B eval114c.py $DL $E/lr3_render prd_hp_s10202=$R/runs/lr3_prd_hp_s10202 \
    own_hp_s10202=$R/runs/lr3_own_hp_s10202 prd_ord_s10202=$R/runs/lr3_prd_ord_s10202 > $E/log_lr3_render.log 2>&1 ) & PL=$!
$PY -B $S/frames118c.py $BXML $BEXP $DB $E/bmw_frames 16384 512 256 prd_hp_s10202=$R/runs/bmw_prd_hp_s10202 prd_hp_s10203=$R/runs/bmw_prd_hp_s10203 \
  prd_ord_s10202=$R/runs/bmw_prd_ord_s10202 own_hp_s10202=$R/runs/bmw_own_hp_s10202 > $E/log_bmw_frames.log 2>&1 || fail bmw_frames
grep -q FRAMES_COMPLETE $E/log_bmw_frames.log || fail "frames incomplete"
log "bmw frames done"
wait $PL || fail "lr3 renders"
log "lr3 renders done"
touch $E/AMD2_DONE; log AMD2_DONE
