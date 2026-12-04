#!/bin/bash
# WL118: stage the committed code on LabServer69 (~/rest_wl118) without starting anything on the GPU.
#   bash experiments/ecro_gr118/deploy118.sh [COMMIT]
# Code: git archive of COMMIT (LF, core.autocrlf=false). Data: links to the authenticated inputs already on the server (read only):
#   WL100 checkpoints + configs (~/rest_dyn101), WL101 references (~/rest_dyn101), WL114 / WL115 SSS checkpoints and references
#   (~/rest_sa116b/repo/results), WL114C LR3 checkpoints and WL114B LR3 geometry. WL118 writes only results/ecro_gr118 and out/.
#   The staged copy is NOT a git work tree: the deployed commit is recorded in DEPLOYED_COMMIT; no WL118 script calls git.
set -euo pipefail
C=${1:-HEAD}
REPO=$(git rev-parse --show-toplevel)
cd "$REPO"
SHA=$(git rev-parse "$C")
H=LabServer69
W='~/rest_wl118'
ssh $H "mkdir -p $W/repo/results/ecro_gr118 $W/repo/results/ecro_lr3_114c/server $W/repo/results/ecro_lr3_114a/primary/data $W/out"
git -c core.autocrlf=false archive --format=tar "$SHA" experiments | ssh $H "cd $W/repo && tar xf - && echo $SHA > DEPLOYED_COMMIT"
ssh $H "cd $W/repo/results && ln -sfn ~/rest_dyn101/results/ecro_material100 ecro_material100 && ln -sfn ~/rest_dyn101/results/ecro_dyn101 ecro_dyn101 \
  && ln -sfn ~/rest_sa116b/repo/results/ecro_fd114 ecro_fd114 && ln -sfn ~/rest_sa116b/repo/results/ecro_sr115 ecro_sr115 \
  && ln -sfn ~/rest_wl114c/results/VDEN ecro_lr3_114c/server/VDEN \
  && ln -sfn ~/rest_wl114b/data_lr3/data/geometry.npz ecro_lr3_114a/primary/data/geometry.npz"
ssh $H "cd $W/repo/results && sha256sum ecro_material100/sss/model.pt ecro_material100/near/model.pt ecro_lr3_114c/server/VDEN/F_10202/model.pt \
  ecro_fd114/primary/stageC/OB1/model.pt ecro_fd114/primary/stageC/B1/model.pt ecro_fd114/primary/stageC/B2/model.pt \
  ecro_sr115/primary/stageC/CAR1/model.pt ecro_sr115/primary/stageC/CAR2/model.pt ecro_lr3_114a/primary/data/geometry.npz | tee $W/out/deployed_hashes.txt; cat $W/repo/DEPLOYED_COMMIT"
