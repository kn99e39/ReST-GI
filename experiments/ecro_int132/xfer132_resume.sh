#!/usr/bin/env bash
# WL132 Amendment 2 execution recovery: resume the xfer132.sh hand-off after its detached processes were killed
# externally on the PC (2026-12-15 ~01:37 KST, transfer stopped at ~38 of 75 GB; disclosed in worklog 132).
# Same data, same manifest (results/int132/primary/xfer69_manifest.sha256, written by xfer132.sh at 00:36), same code
# staging (commit e7cdb40a, already on 69), same verification and launch as xfer132.sh steps 4-5:
#   1. remote sha256sum -c of the existing manifest -> list of files missing or not matching on 69
#   2. send exactly those files (tar | ssh, file list), retry once
#   3. remote sha256sum -c of the full manifest; on success launch chain132_69.sh detached on 69
set -uo pipefail
REPO=/c/Projects/ReST-GI
cd "$REPO"
P=results/int132/primary
ST="$P/xfer69.status"; LOG="$P/xfer69.log"; MAN="$P/xfer69_manifest.sha256"
R=rest_int132/repo
H=LabServer69
say() { echo "$(date -Is) $*" >> "$LOG"; }
say "RESUME xfer132_resume (pid $$): previous transfer processes were killed externally at ~01:37"
echo "RESUME_CHECK $(date -Is) pid $$" > "$ST"
scp -q "$MAN" $H:$R/$P/xfer69_manifest.sha256 || { echo "FAILED manifest copy $(date -Is)" > "$ST"; exit 1; }
ssh $H "cd ~/$R && sha256sum -c $P/xfer69_manifest.sha256 2>/dev/null | grep -v ': OK\$' | sed 's/: [A-Z].*\$//' > $P/xfer69_resume_missing.lst; wc -l < $P/xfer69_resume_missing.lst" > "$P/xfer69_resume_count.txt" \
  || { echo "FAILED resume check $(date -Is)" > "$ST"; exit 1; }
scp -q $H:$R/$P/xfer69_resume_missing.lst "$P/xfer69_resume_missing.lst" || { echo "FAILED list copy $(date -Is)" > "$ST"; exit 1; }
n=$(wc -l < "$P/xfer69_resume_missing.lst")
say "resume check: $(wc -l < "$MAN") manifest files, $n missing or not matching on $H"

echo "TRANSFER_RESUME $(date -Is) $n files" > "$ST"
if [ "$n" -gt 0 ]; then
  ok=0
  for attempt in 1 2; do
    t0=$(date +%s)
    if tar cf - -T "$P/xfer69_resume_missing.lst" | ssh $H "cd ~/$R && tar xf - 2>/dev/null"; then
      say "resume stream ok (attempt $attempt, $(( $(date +%s) - t0 )) s)"; ok=1; break
    fi
    say "resume stream failed (attempt $attempt)"
  done
  [ $ok = 1 ] || { echo "FAILED transfer $(date -Is)" > "$ST"; exit 1; }
fi

echo "VERIFY $(date -Is)" > "$ST"
if ssh $H "cd ~/$R && sha256sum -c --quiet $P/xfer69_manifest.sha256 > $P/xfer69_verify.log 2>&1"; then
  say "remote sha256 verification: all $(wc -l < "$MAN") files OK"
else
  ssh $H "tail -5 ~/$R/$P/xfer69_verify.log" >> "$LOG" 2>&1
  say "remote sha256 verification FAILED"; echo "FAILED verify $(date -Is)" > "$ST"; exit 1
fi

echo "LAUNCH $(date -Is)" > "$ST"
ssh $H "cd ~/$R && (setsid nohup bash experiments/ecro_int132/chain132_69.sh > $P/chain69.out 2>&1 < /dev/null &) ; sleep 5; cat $P/chain69.status" >> "$LOG" 2>&1 \
  || { echo "FAILED launch $(date -Is)" > "$ST"; exit 1; }
say "chain132_69.sh launched on $H"
echo "LAUNCHED_69 $(date -Is)" > "$ST"
