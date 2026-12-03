#!/usr/bin/env bash
# WL116 (Denoise_Reconstructor): deploy code to the Main RTX 5080 host (ssh Main, Windows) at C:\Projects\rep116\repo.
#   deploy116.sh          git archive HEAD experiments (committed code only: every evidence run uses this)
#   deploy116.sh --dev    + overlay of the working-tree experiments/ecro_rep116 (development / smoke only, never evidence)
# Run from the repository root on the Mac. results\ecro_rep116 is never touched.
set -eu
H=Main
git archive --format=zip HEAD experiments > /tmp/rep116_code.zip
scp -q /tmp/rep116_code.zip $H:C:/Projects/rep116/code.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep116\\code.zip C:\\Projects\\rep116\\repo\""
if [ "${1:-}" = "--dev" ]; then
  (cd experiments && zip -qr /tmp/rep116_dev.zip ecro_rep116 -x '*.pyc' -x '*/__pycache__/*')
  scp -q /tmp/rep116_dev.zip $H:C:/Projects/rep116/dev.zip
  ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep116\\dev.zip C:\\Projects\\rep116\\repo\\experiments\""
  rm -f /tmp/rep116_dev.zip
  echo "DEV overlay (working tree) on $(git rev-parse --short HEAD)"
fi
ssh $H "if not exist C:\\Projects\\rep116\\repo\\results\\ecro_rep116 mkdir C:\\Projects\\rep116\\repo\\results\\ecro_rep116"
echo "deployed $(git rev-parse --short HEAD) $(date '+%F %T')"
