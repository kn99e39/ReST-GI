#!/usr/bin/env bash
# XRI development smoke deployment (never evidence): C:\Projects\recon_xri\dev\C = git archive HEAD experiments + an overlay of the
# working tree's brought files and experiments/ecro_recon_xri; C:\Projects\recon_xri\dev\D = 18d94c94 (once). Outputs go to
# C:\Projects\recon_xri\dev\out. Run from the integration checkout: deploy_dev_xri.sh FILELIST (the brought paths, one per line)
set -eu
H=Main
P=experiments/ecro_recon_xri
S=$(mktemp -d)
ssh $H "if not exist C:\\Projects\\recon_xri\\dev mkdir C:\\Projects\\recon_xri\\dev"
ssh $H "if exist C:\\Projects\\recon_xri\\dev\\C rmdir /s /q C:\\Projects\\recon_xri\\dev\\C" || { echo "ABORT: dev\\C in use"; exit 1; }
git archive --format=zip HEAD experiments > "$S/devC.zip"
(cat "$1"; git ls-files -co --exclude-standard $P) | sort -u | zip -q "$S/overlay.zip" -@
scp -q "$S/devC.zip" "$S/overlay.zip" "$H:C:/Projects/recon_xri/dev/"
ssh $H "mkdir C:\\Projects\\recon_xri\\dev\\C & powershell -NoProfile -Command \"Expand-Archive C:\\Projects\\recon_xri\\dev\\devC.zip C:\\Projects\\recon_xri\\dev\\C; Expand-Archive -Force C:\\Projects\\recon_xri\\dev\\overlay.zip C:\\Projects\\recon_xri\\dev\\C\""
ssh $H "mkdir C:\\Projects\\recon_xri\\dev\\C\\results & for %X in (ecro_lr3_114c ecro_sr115 ecro_fd114 ecro_material100) do mklink /J C:\\Projects\\recon_xri\\dev\\C\\results\\%X C:\\Projects\\rep115\\repo\\results\\%X" >/dev/null
ssh $H "mklink /J C:\\Projects\\recon_xri\\dev\\C\\results\\ecro_lr3_114a C:\\Projects\\ReST-GI\\results\\ecro_lr3_114a" >/dev/null
if ssh $H "if exist C:\\Projects\\recon_xri\\dev\\D (exit 0) else (exit 1)"; then :; else
  git archive --format=zip 18d94c94 experiments > "$S/devD.zip"
  scp -q "$S/devD.zip" "$H:C:/Projects/recon_xri/dev/"
  ssh $H "mkdir C:\\Projects\\recon_xri\\dev\\D & powershell -NoProfile -Command \"Expand-Archive C:\\Projects\\recon_xri\\dev\\devD.zip C:\\Projects\\recon_xri\\dev\\D\""
  ssh $H "mkdir C:\\Projects\\recon_xri\\dev\\D\\results & for %X in (ecro_lr3_114c ecro_sr115 ecro_fd114 ecro_material100) do mklink /J C:\\Projects\\recon_xri\\dev\\D\\results\\%X C:\\Projects\\rep115\\repo\\results\\%X" >/dev/null
  ssh $H "mklink /J C:\\Projects\\recon_xri\\dev\\D\\results\\ecro_lr3_114a C:\\Projects\\ReST-GI\\results\\ecro_lr3_114a" >/dev/null
fi
for f in $P/main/*.cmd $P/main/*.ps1; do
  sed 's/$/\r/' "$f" > "$S/$(basename "$f")"
  scp -q "$S/$(basename "$f")" "$H:C:/Projects/recon_xri/$(basename "$f")"
done
rm -rf "$S"
echo "dev deployed (HEAD $(git rev-parse --short HEAD) + working tree overlay) $(date '+%F %T')"
