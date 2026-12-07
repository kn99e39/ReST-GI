#!/bin/bash
# WL118C Amendment 1 (descriptive only, protocol/amendment1_118c.json): renders and contract checks of the Stage C checkpoints.
# LabServer69, detached; resumable (frames118c / eval114c / contract118c skip finished outputs). Writes AMD1_DONE or FAILED.
set -E -o pipefail
B=$HOME/rest_stab118c; C=$B/repo_cd/experiments/ecro_stab118c; R=$B/results/stageCD; E=$R/amd1; mkdir -p $E
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python; PYT=$HOME/venvs/transgi/bin/python
DB=$B/bmw/primary/data; DL=$HOME/rest_wl114b/data_lr3/data
BXML=$B/bmw/scene_v2/scene_bmw118b.xml; BEXP=$B/bmw/scene_v2/export_bmw118b.json
LXML=$HOME/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 LD_LIBRARY_PATH=$HOME/toolchains/xb69_gcc11/lib:${LD_LIBRARY_PATH:-}
log() { echo "$(date -u +%FT%TZ) $*" >> $E/amd1.log; }
fail() { log "FAILED $*"; touch $E/FAILED; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $E/gpu.log 2>&1 &
GL=$!; trap 'kill $GL 2>/dev/null' EXIT
log "amd1 start commit $(cat $B/repo_cd/COMMIT)"
# LR3 renders and contracts run beside the BMW frames (small GPU share)
(
  cd $C/../ecro_lr3_114c && WL114C_XML=$LXML $PYT -B eval114c.py $DL $E/lr3_render CAND_lr3_s10202=$R/CAND_lr3_s10202 BASE_lr3_s10202=$R/BASE_lr3_s10202 \
    > $E/log_lr3_render.log 2>&1 || exit 1
  $PY -B $C/contract118c.py $DL $E/contract_lr3.json CAND_lr3_s10202=$R/CAND_lr3_s10202 BASE_lr3_s10202=$R/BASE_lr3_s10202 > $E/log_contract_lr3.log 2>&1 || exit 1
  $PY -B $C/contract118c.py $DB $E/contract_bmw.json CAND_bmw_s10202=$R/CAND_bmw_s10202 BASE_bmw_s10202=$R/BASE_bmw_s10202 > $E/log_contract_bmw.log 2>&1 || exit 1
) & PL=$!
$PY -B $C/frames118c.py $BXML $BEXP $DB $E/bmw_frames 16384 512 256 oracle=oracle CAND_bmw_s10202=$R/CAND_bmw_s10202 \
  CAND_bmw_s10203=$R/CAND_bmw_s10203 CAND_bmw_s10208=$R/CAND_bmw_s10208 BASE_bmw_s10202=$R/BASE_bmw_s10202 > $E/log_bmw_frames.log 2>&1 || fail bmw_frames
grep -q FRAMES_COMPLETE $E/log_bmw_frames.log || fail "frames incomplete"
log "bmw frames done"
wait $PL || fail "lr3 renders / contracts"
log "lr3 renders and contracts done"
touch $E/AMD1_DONE; log AMD1_DONE
