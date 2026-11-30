#!/usr/bin/env bash
# WL113: deploy the committed code (git archive HEAD experiments) to LabServer69 ~/rest_rep113/repo and link
# the authenticated WL114 / WL115 / WL100 inputs from ~/rest_sa116a/repo/results (read by use only). Safe to rerun between
# chain steps (code only; OUT = results/ecro_rep113 is never touched). Run from the repository root on the Mac.
set -eu
H=LabServer69
git archive HEAD experiments | ssh $H 'mkdir -p ~/rest_rep113/repo && tar --warning=no-timestamp -xf - -C ~/rest_rep113/repo'
ssh $H 'set -eu; mkdir -p ~/rest_rep113/repo/results; cd ~/rest_rep113/repo/results
for d in ecro_material100 ecro_fd114 ecro_sr115 ecro_sss113; do
  if [ ! -e $d ]; then ln -s ~/rest_sa116a/repo/results/$d $d; fi
  [ -L $d ] || { echo "results/$d exists and is not a link"; exit 1; }
done
mkdir -p ecro_rep113
echo "deployed $(date "+%F %T")"; ls -la | grep -E "ecro_(material100|fd114|sr115|sss113|rep113)"'
