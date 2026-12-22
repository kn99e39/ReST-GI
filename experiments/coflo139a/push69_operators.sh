#!/bin/bash
# WL139A: copy the WL139 sss operators (2 GB) to LabServer69 and mark them after a sha256 check (PC-side, detached)
cd /c/Projects/ReST-GI
F=results/coflo139/phase_c/sss_operators.pt
S=results/coflo139a/push69_operators.status
echo "start $(date +%T)" > $S
H=6b4b9df118bab269cf0b160bebdc1e34f1734bcdc0adb2510f52f04919d26723   # Get-FileHash SHA256 on the PC
echo "local $H" >> $S
for try in 1 2 3; do
  scp -q $F LabServer69:rest_coflo139a/repo/$F < /dev/null || { echo "scp fail $try $(date +%T)" >> $S; continue; }
  R=$(ssh LabServer69 "sha256sum ~/rest_coflo139a/repo/$F | cut -c1-64" < /dev/null)
  echo "remote $R $(date +%T)" >> $S
  if [ "$R" = "$H" ]; then ssh LabServer69 "touch ~/rest_coflo139a/repo/results/coflo139/phase_c/sss_operators.ok" < /dev/null; echo "ok $(date +%T)" >> $S; exit 0; fi
done
echo "failed $(date +%T)" >> $S
