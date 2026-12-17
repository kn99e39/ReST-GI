#!/usr/bin/env bash
# WL132 PREVIEW render (owner request, 2026-12-16): LR3 h2 s13201 as soon as its LabServer69 training ends, local RTX 5080.
# Outside the protocol: own folder results/int132/preview, no phase-2 input or output touched, no verdict.
# No GPU use before that training has ended (owner, 2026-12-16). One render: native (C2), both finished scalar arms, h2 s13201.
# Start (detached): launch132.ps1 -Script C:/Projects/ReST-GI/experiments/ecro_int132/preview/chain_preview132.sh
set -uo pipefail
exec < /dev/null
R=C:/Projects/ReST-GI; cd "$R" || exit 2
V=results/int132/preview; P=results/int132/primary; H=LabServer69; RP=rest_int132/repo/$P
PY=C:/Users/dna10/rest_rt117_venv/Scripts/python.exe
REF=C:/Users/dna10/TransGI-Reproduction-data/runs/living_room_3/reference/static_V0.npz
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
mkdir -p $V/train $V/logs
st() { echo "$* $(date -Is)" | tee $V/preview.status >> $V/preview.log; }
die() { st "FAILED $*"; exit 1; }
fetch() {   # fetch RUN : model.pt, model_meta.json, training.json, checked against the sha256 computed on 69
  mkdir -p $V/train/$1
  scp -q -o BatchMode=yes $H:$RP/train/$1/{model.pt,model_meta.json,training.json} $V/train/$1/ || return 1
  local a b
  a=$(ssh -o BatchMode=yes $H "cd ~/$RP/train/$1 && sha256sum model.pt model_meta.json training.json | cut -c1-64") || return 1
  b=$(cd $V/train/$1 && sha256sum model.pt model_meta.json training.json | cut -c1-64) || return 1
  [ -n "$a" ] && [ "$a" = "$b" ]
}
gpu_free() {   # 5 checks, 60 s apart, without any python process on the GPU and with phase 2 still waiting
  local n=0
  while [ $n -lt 5 ]; do
    grep -q '^WAITING_69' $P/phase2.status || die "phase 2 has started: preview not run"
    if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -qi python; then n=0; else n=$((n+1)); fi
    sleep 60
  done
}
render() {  # render NAME : frames of every checkpoint present in $V/train (unchanged phase-2 renderer), then images
  st "WAITING_GPU $1"; gpu_free
  st "RENDERING $1"
  "$PY" -B experiments/ecro_int132/eval132_lr3.py --worker intframes --out $V/$1 --c0 $REF --train-root $V/train > $V/logs/$1.log 2>&1 || die "render $1"
  grep -q 'FRAMES ERROR' $V/logs/$1.log && die "render $1 (arm error)"
  "$PY" -B experiments/ecro_int132/preview/preview_images.py --frames $V/$1/frames --out $V/$1/images >> $V/logs/$1.log 2>&1 || die "images $1"
  st "IMAGES_READY $1"
}
st "BEGIN pid $$"
for r in lr3_scalar_s13201 lr3_scalar_s13202; do fetch $r || die "fetch $r"; done
st "WAITING_TRAINING lr3_h2_s13201"
while :; do
  s=$(ssh -o ConnectTimeout=20 -o BatchMode=yes $H "cd ~/$RP && [ -f train/lr3_h2_s13201/model.pt ] && grep -o '\"status\": *\"[A-Za-z0-9_]*\"' train/lr3_h2_s13201/training.json | head -1; head -1 chain69.status" 2>/dev/null || true)
  case "$s" in *'"completed"'*) break ;; *STOP_*|*FAILED*) die "training ended: $s" ;; esac
  sleep 120
done
sleep 30
fetch lr3_h2_s13201 || die "fetch lr3_h2_s13201"
render h2_s13201
st "PREVIEW_DONE"
