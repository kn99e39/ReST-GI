#!/usr/bin/env bash
# WL117 (Denoise_Reconstructor): deploy code to the Main RTX 5080 host (ssh Main, Windows) at C:\Projects\rep117\repo.
#   deploy117.sh          git archive HEAD experiments (committed code only: every evidence run uses this)
#   deploy117.sh --dev    + overlay of the working-tree experiments/ecro_rep117 (development / smoke only, never evidence)
# Run from the repository root on the Mac. results\ecro_rep117 is never touched.
set -eu
H=Main
ssh $H "if not exist C:\\Projects\\rep117 mkdir C:\\Projects\\rep117"
git archive --format=zip HEAD experiments > /tmp/rep117_code.zip
ssh $H "if exist C:\\Projects\\rep117\\repo\\experiments\\ecro_rep117 rmdir /s /q C:\\Projects\\rep117\\repo\\experiments\\ecro_rep117" \
  || { echo "ABORT: could not remove the remote ecro_rep117 (a running job uses it as its directory?) - nothing deployed; deploy to another tree"; exit 1; }
scp -q /tmp/rep117_code.zip $H:C:/Projects/rep117/code.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep117\\code.zip C:\\Projects\\rep117\\repo\""
if [ "${1:-}" = "--dev" ]; then
  (cd experiments && zip -qr /tmp/rep117_dev.zip ecro_rep117 -x '*.pyc' -x '*/__pycache__/*')
  scp -q /tmp/rep117_dev.zip $H:C:/Projects/rep117/dev.zip
  ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep117\\dev.zip C:\\Projects\\rep117\\repo\\experiments\""
  rm -f /tmp/rep117_dev.zip
  echo "DEV overlay (working tree) on $(git rev-parse --short HEAD)"
fi
for f in experiments/ecro_rep117/main/*.cmd experiments/ecro_rep117/main/*.ps1; do
  sed 's/$/\r/' "$f" > /tmp/rep117_$(basename "$f")
  scp -q /tmp/rep117_$(basename "$f") $H:C:/Projects/rep117/$(basename "$f")
  rm -f /tmp/rep117_$(basename "$f")
done
rm -f /tmp/rep117_code.zip
echo "deployed $(git rev-parse --short HEAD) $(date '+%F %T')"
