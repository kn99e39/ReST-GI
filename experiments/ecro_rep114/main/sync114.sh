#!/usr/bin/env bash
# WL114 development sync: copy the working-tree ecro_rep114 code to Main (development runs only; evidence runs use
# deploy114.sh = the committed tree).
set -eu
cd "$(dirname "$0")/.."
ssh Main "if not exist C:\\Projects\\rep114\\repo\\experiments\\ecro_rep114\\protocol mkdir C:\\Projects\\rep114\\repo\\experiments\\ecro_rep114\\protocol"
scp -q *.py Main:C:/Projects/rep114/repo/experiments/ecro_rep114/
[ -d protocol ] && scp -q protocol/*.json Main:C:/Projects/rep114/repo/experiments/ecro_rep114/protocol/ 2>/dev/null || true
echo synced
