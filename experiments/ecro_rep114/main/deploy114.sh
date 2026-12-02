#!/usr/bin/env bash
# WL114 (Denoise_Reconstructor): deploy the committed code (git archive HEAD experiments) to the Main RTX 5080 host
# (ssh Main, Windows) at C:\Projects\rep114\repo. Safe to rerun (code only; results\ecro_rep114 is never touched).
# Run from the repository root on the Mac. Inputs are copied once by inputs114.cmd (authenticated by sha256 in Stage A).
set -eu
H=Main
git archive --format=zip HEAD experiments > /tmp/rep114_code.zip
scp -q /tmp/rep114_code.zip $H:C:/Projects/rep114/code.zip
ssh $H "powershell -NoProfile -Command \"Expand-Archive -Force C:\\Projects\\rep114\\code.zip C:\\Projects\\rep114\\repo\""
ssh $H "if not exist C:\\Projects\\rep114\\repo\\results\\ecro_rep114 mkdir C:\\Projects\\rep114\\repo\\results\\ecro_rep114"
echo "deployed $(git rev-parse --short HEAD) $(date '+%F %T')"
