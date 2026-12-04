#!/usr/bin/env bash
# WL117 Amendment QC: prepare the pristine native upstream tree A (git archive of d00221f2, read-only, results / external as read-only
# junctions to Main's OWN working-tree artifacts) and the tools folder (the standalone dump script); run from the repository root on the Mac.
# The imported tree B is the normal deployment (experiments/ecro_rep117/main/deploy117.sh). Main's own directories are never written.
set -eu
H=Main
S=$(mktemp -d)
git archive --format=zip d00221f2 experiments > "$S/up_d00221f2.zip"
ssh $H "if exist C:\\Projects\\rep117a\\up (echo EXISTS_ABORT & exit 1) else (mkdir C:\\Projects\\rep117a\\up & mkdir C:\\Projects\\rep117a\\tools)"
scp -q "$S/up_d00221f2.zip" $H:C:/Projects/rep117a/up_d00221f2.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive C:\\Projects\\rep117a\\up_d00221f2.zip C:\\Projects\\rep117a\\up\""
ssh $H "mkdir C:\\Projects\\rep117a\\up\\results & for %X in (ecro_lr3_114a ecro_lr3_114c ecro_sr115 ecro_fd114 ecro_material100) do mklink /J C:\\Projects\\rep117a\\up\\results\\%X C:\\Projects\\ReST-GI\\results\\%X"
ssh $H "mklink /J C:\\Projects\\rep117a\\up\\external C:\\Projects\\ReST-GI\\external & attrib +R C:\\Projects\\rep117a\\up\\experiments\\* /S"
scp -q experiments/ecro_rep117/amend_qc/upcmp_qc.py $H:C:/Projects/rep117a/tools/upcmp_qc.py
rm -rf "$S"
echo "A tree: d00221f2 (read-only) at C:/Projects/rep117a/up"
