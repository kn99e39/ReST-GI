#!/bin/bash
# WL117: stage the committed runtime on LabServer69 (~/rest_rt117) without starting anything on the GPU.
#   bash experiments/ecro_rt117/deploy117.sh [COMMIT]
# Code: git archive of COMMIT (LF, core.autocrlf=false). Data: links / copies of the authenticated inputs already on the server
# (WL101 workspace, WL114B LR3 dataset geometry, WL114C checkpoints and evaluation readouts) + the WL114 / WL115 F3 checkpoints from
# the PC (small files). Idempotent.
set -euo pipefail
C=${1:-HEAD}
REPO=$(git rev-parse --show-toplevel)
cd "$REPO"
SHA=$(git rev-parse "$C")
H=LabServer69
W='~/rest_rt117'
ssh $H "mkdir -p $W/repo $W/results/ecro_lr3_114a/primary/data $W/results/ecro_lr3_114c/server $W/results/ecro_fd114/primary/stageC/OB1 $W/results/ecro_fd114/primary/stageC/B1 $W/results/ecro_sr115/primary/stageC/CAR1 $W/out"
git -c core.autocrlf=false archive --format=tar "$SHA" experiments | ssh $H "cd $W/repo && tar xf - && echo $SHA > DEPLOYED_COMMIT"
ssh $H "cd $W && ln -sfn ~/rest_wl114c/results/VDEN results/ecro_lr3_114c/server/VDEN && ln -sfn ~/rest_wl114c/results/eval results/ecro_lr3_114c/eval \
  && ln -sfn ~/rest_wl114b/data_lr3/data/geometry.npz results/ecro_lr3_114a/primary/data/geometry.npz \
  && mkdir -p results/ecro_material100 && cp -n ~/rest_dyn101/results/ecro_material100/configs.json results/ecro_material100/ \
  && cp -rn ~/rest_dyn101/results/ecro_material100/sss ~/rest_dyn101/results/ecro_material100/near results/ecro_material100/ \
  && ln -sfn $W/results repo/results"
for p in results/ecro_fd114/primary/stageC/OB1 results/ecro_fd114/primary/stageC/B1 results/ecro_sr115/primary/stageC/CAR1; do
  scp -q "$p/model.pt" "$p/training.json" "$H:$W/$p/"
done
ssh $H "cd $W && sha256sum results/ecro_lr3_114c/server/VDEN/F_1020*/model.pt results/ecro_material100/*/model.pt results/ecro_fd114/primary/stageC/*/model.pt results/ecro_sr115/primary/stageC/CAR1/model.pt | tee out/deployed_hashes.txt; cat repo/DEPLOYED_COMMIT"
