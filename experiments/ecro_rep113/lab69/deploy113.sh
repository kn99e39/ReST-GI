#!/usr/bin/env bash
# WL113: deploy the committed code (git archive HEAD experiments) to LabServer69 ~/rest_rep113/repo and check
# the authenticated WL114 / WL115 / WL100 inputs (read by use only). Safe to rerun between
# chain steps (code only; OUT = results/ecro_rep113 is never touched). Run from the repository root on the Mac.
set -eu
H=LabServer69
git archive HEAD experiments | ssh $H 'mkdir -p ~/rest_rep113/repo && tar --warning=no-timestamp -xf - -C ~/rest_rep113/repo'
# Inputs are hard-linked copies (cp -al, same file system, no extra space) made once from the authenticated WL116 staging
# copy (~/rest_sa116a, renamed ~/rest_sa116b by its owner session on 2026-12-01; the original symlinks broke). Hard links keep
# WL113 independent of later renames / deletions there. This script only checks that they exist.
ssh $H 'set -eu; mkdir -p ~/rest_rep113/repo/results; cd ~/rest_rep113/repo/results
for d in ecro_material100 ecro_fd114 ecro_sr115 ecro_sss113; do
  [ -d $d ] && [ ! -L $d ] || { echo "results/$d missing (make it once: cp -al <authenticated copy>/results/$d $d)"; exit 1; }
done
mkdir -p ecro_rep113
echo "deployed $(date "+%F %T")"; ls -la | grep -E "ecro_(material100|fd114|sr115|sss113|rep113)"'
