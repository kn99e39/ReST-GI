#!/usr/bin/env bash
# WL115 (Denoise_Reconstructor): deploy code to the Main RTX 5080 host (ssh Main, Windows) at C:\Projects\rep115\repo.
#   deploy115.sh          git archive HEAD experiments (committed code only: every evidence run uses this)
#   deploy115.sh --dev    + overlay of the working-tree experiments/ecro_rep115 (development / smoke only, never evidence)
# Run from the repository root on the Mac. results\ecro_rep115 is never touched.
set -eu
H=Main
git archive --format=zip HEAD experiments > /tmp/rep115_code.zip
scp -q /tmp/rep115_code.zip $H:C:/Projects/rep115/code.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep115\\code.zip C:\\Projects\\rep115\\repo\""
if [ "${1:-}" = "--dev" ]; then
  (cd experiments && zip -qr /tmp/rep115_dev.zip ecro_rep115 -x '*.pyc' -x '*/__pycache__/*')
  scp -q /tmp/rep115_dev.zip $H:C:/Projects/rep115/dev.zip
  ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep115\\dev.zip C:\\Projects\\rep115\\repo\\experiments\""
  rm -f /tmp/rep115_dev.zip
  echo "DEV overlay (working tree) on $(git rev-parse --short HEAD)"
fi
ssh $H "if not exist C:\\Projects\\rep115\\repo\\results\\ecro_rep115 mkdir C:\\Projects\\rep115\\repo\\results\\ecro_rep115"
echo "deployed $(git rev-parse --short HEAD) $(date '+%F %T')"
