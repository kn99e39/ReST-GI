#!/usr/bin/env bash
# XRI evidence deployment to the Main host (run from the integration checkout on the Mac):
#   deploy_xri.sh A_COMMIT C_COMMIT D_COMMIT
# Creates NEW trees C:\Projects\recon_xri\{A,C,D} = git archive <commit> experiments (aborts if any tree exists: never redeploys into a
# tree a job may use), results junctions to the WL117 deployment's targets (read-only use), experiments\ marked read-only (no junction
# below it), the git blob lists, the runtime-dependency list, the wrappers (CRLF) and the standalone native dump tool
# (Denoise_Reconstructor@18d94c94:experiments/ecro_rep117/amend_qc/upcmp_qc.py, unchanged).
set -eu
H=Main
P=experiments/ecro_recon_xri
A=$(git rev-parse --verify "$1^{commit}"); C=$(git rev-parse --verify "$2^{commit}"); D=$(git rev-parse --verify "$3^{commit}")
S=$(mktemp -d)
ssh $H "if not exist C:\\Projects\\recon_xri mkdir C:\\Projects\\recon_xri"
ssh $H "if exist C:\\Projects\\recon_xri\\A (echo EXISTS_ABORT & exit 1) else if exist C:\\Projects\\recon_xri\\C (echo EXISTS_ABORT & exit 1) else if exist C:\\Projects\\recon_xri\\D (echo EXISTS_ABORT & exit 1)"
for spec in "A $A" "C $C" "D $D"; do
  set -- $spec; n=$1; c=$2
  git archive --format=zip "$c" experiments > "$S/$n.zip"
  ssh $H "mkdir C:\\Projects\\recon_xri\\$n"
  scp -q "$S/$n.zip" "$H:C:/Projects/recon_xri/$n.zip"
  ssh $H "powershell -NoProfile -Command \"Expand-Archive C:\\Projects\\recon_xri\\$n.zip C:\\Projects\\recon_xri\\$n\""
  ssh $H "mkdir C:\\Projects\\recon_xri\\$n\\results & for %X in (ecro_lr3_114c ecro_sr115 ecro_fd114 ecro_material100) do mklink /J C:\\Projects\\recon_xri\\$n\\results\\%X C:\\Projects\\rep115\\repo\\results\\%X" >/dev/null
  ssh $H "mklink /J C:\\Projects\\recon_xri\\$n\\results\\ecro_lr3_114a C:\\Projects\\ReST-GI\\results\\ecro_lr3_114a" >/dev/null
  ssh $H "attrib +R C:\\Projects\\recon_xri\\$n\\experiments\\* /S & echo $c> C:\\Projects\\recon_xri\\$n\\DEPLOYED_COMMIT.txt"
  python3 $P/tools/blobs_xri.py "$c" > "$S/blobs_$n.json"
done
python3 $P/tools/blobs_xri.py --runtime-dirs > "$S/runtime_dirs.json"
ssh $H "if not exist C:\\Projects\\recon_xri\\blobs mkdir C:\\Projects\\recon_xri\\blobs & if not exist C:\\Projects\\recon_xri\\tools mkdir C:\\Projects\\recon_xri\\tools"
scp -q "$S"/blobs_*.json "$S/runtime_dirs.json" "$H:C:/Projects/recon_xri/blobs/"
git show 18d94c94:experiments/ecro_rep117/amend_qc/upcmp_qc.py > "$S/upcmp_qc.py"
scp -q "$S/upcmp_qc.py" "$H:C:/Projects/recon_xri/tools/upcmp_qc.py"
for f in $P/main/*.cmd $P/main/*.ps1; do
  sed 's/$/\r/' "$f" > "$S/$(basename "$f")"
  scp -q "$S/$(basename "$f")" "$H:C:/Projects/recon_xri/$(basename "$f")"
done
rm -rf "$S"
echo "deployed A=$A C=$C D=$D $(date '+%F %T')"
