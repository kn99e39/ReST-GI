#!/usr/bin/env bash
# WL116A (Denoise_Reconstructor): deploy code to the Main RTX 5080 host (ssh Main, Windows) at C:\Projects\rep116a\repo.
#   deploy116a.sh          git archive HEAD experiments (committed code only: every evidence run uses this)
#   deploy116a.sh --dev    + overlay of the working-tree experiments/ecro_rep116a (development / smoke only, never evidence)
# Run from the repository root on the Mac. results\ecro_rep116a is never touched.
set -eu
H=Main
ssh $H "if not exist C:\\Projects\\rep116a mkdir C:\\Projects\\rep116a"
git archive --format=zip HEAD experiments > /tmp/rep116a_code.zip
ssh $H "if exist C:\\Projects\\rep116a\\repo\\experiments\\ecro_rep116a rmdir /s /q C:\\Projects\\rep116a\\repo\\experiments\\ecro_rep116a"
scp -q /tmp/rep116a_code.zip $H:C:/Projects/rep116a/code.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep116a\\code.zip C:\\Projects\\rep116a\\repo\""
if [ "${1:-}" = "--dev" ]; then
  (cd experiments && zip -qr /tmp/rep116a_dev.zip ecro_rep116a -x '*.pyc' -x '*/__pycache__/*')
  scp -q /tmp/rep116a_dev.zip $H:C:/Projects/rep116a/dev.zip
  ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep116a\\dev.zip C:\\Projects\\rep116a\\repo\\experiments\""
  rm -f /tmp/rep116a_dev.zip
  echo "DEV overlay (working tree) on $(git rev-parse --short HEAD)"
fi
for f in experiments/ecro_rep116a/main/*.cmd experiments/ecro_rep116a/main/*.ps1; do
  sed 's/$/\r/' "$f" > /tmp/rep116a_$(basename "$f")
  scp -q /tmp/rep116a_$(basename "$f") $H:C:/Projects/rep116a/$(basename "$f")
  rm -f /tmp/rep116a_$(basename "$f")
done
rm -f /tmp/rep116a_code.zip
echo "deployed $(git rev-parse --short HEAD) $(date '+%F %T')"
