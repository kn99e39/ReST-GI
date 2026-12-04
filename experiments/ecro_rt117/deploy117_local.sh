#!/bin/bash
# WL117 Amendment 1 (owner decision 2026-12-01): stage the committed runtime on the local PC (RTX 5080) for a detached run.
#   bash experiments/ecro_rt117/deploy117_local.sh [COMMIT]          (Git Bash)
# Code: git archive of COMMIT into C:/Users/dna10/rest_rt117/repo (a snapshot, so branch switches in the shared working tree cannot
# change running code). Data: directory junctions repo/results and repo/external -> the main working tree (read-only use; every
# WL117 output goes to C:/Users/dna10/rest_rt117/out). Idempotent; starts nothing on the GPU.
set -euo pipefail
C=${1:-HEAD}
REPO=$(git rev-parse --show-toplevel)
cd "$REPO"
SHA=$(git rev-parse "$C")
W=/c/Users/dna10/rest_rt117
mkdir -p $W/repo $W/out
rm -rf "$W/repo/experiments"
git -c core.autocrlf=false archive --format=tar "$SHA" experiments | tar -xf - -C $W/repo
echo "$SHA" > $W/repo/DEPLOYED_COMMIT
for d in results external; do
  [ -e "$W/repo/$d" ] || MSYS_NO_PATHCONV=1 cmd /c mklink /J "$(cygpath -w $W/repo/$d)" "$(cygpath -w $REPO/$d)"
done
cd $W
sha256sum repo/results/ecro_lr3_114c/server/VDEN/F_1020*/model.pt repo/results/ecro_material100/*/model.pt \
  repo/results/ecro_fd114/primary/stageC/*/model.pt repo/results/ecro_sr115/primary/stageC/CAR1/model.pt \
  repo/results/ecro_lr3_114a/primary/data/geometry.npz | tee out/deployed_hashes_local.txt
tr -d '\r' < "C:/Users/dna10/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml" | sha256sum | sed 's/-$/scene_transgi.xml (LF)/' | tee -a out/deployed_hashes_local.txt
cat repo/DEPLOYED_COMMIT
