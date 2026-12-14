#!/usr/bin/env bash
# WL132 Amendment 2: hand the locally generated training data to LabServer69 and start the training chain there.
# Runs detached on the PC (launch132.ps1 -Script ...\xfer132.sh). Steps:
#   1. wait until chain132_local2.sh has finished data generation (chain.status LOCAL2_DONE; abort on FAILED)
#   2. local sha256 manifest of every transferred data file (repo-relative paths)
#   3. code: git archive of the committed sources (experiments/ecro_int132, ecro86, ecro_lr3_114c) + COMMIT file
#   4. data: three parallel tar | ssh streams (LR3 items, LR3 sidecars, D01 data + relation); retry a failed stream once
#   5. remote sha256sum -c of the manifest; on success launch experiments/ecro_int132/chain132_69.sh detached on 69
set -uo pipefail
REPO=/c/Projects/ReST-GI
cd "$REPO"
P=results/int132/primary
ST="$P/xfer69.status"; LOG="$P/xfer69.log"; MAN="$P/xfer69_manifest.sha256"
R=rest_int132/repo
H=LabServer69
say() { echo "$(date -Is) $*" >> "$LOG"; }
echo "WAITING_LOCAL2 $(date -Is) pid $$" > "$ST"
say "BEGIN xfer132 (pid $$)"
while true; do
  s=$(cat $P/chain.status 2>/dev/null || true)
  case "$s" in
    LOCAL2_DONE*) break ;;
    FAILED*) say "ABORT: local chain status '$s'"; echo "ABORTED $(date -Is) local chain failed" > "$ST"; exit 1 ;;
  esac
  sleep 60
done
say "local data generation done: $s"

echo "HASHING $(date -Is)" > "$ST"
DATA_LR3="results/ecro_lr3_114a/primary/data/geometry.npz results/ecro_lr3_114a/primary/data/geometry.json results/ecro_lr3_114a/primary/data/train results/ecro_lr3_114a/primary/data/val"
DATA_SIDE="$P/lr3_sidecar"
DATA_D01="$P/d01_data results/int132/relation132_lr3.pt"
find $DATA_LR3 $DATA_SIDE $DATA_D01 -type f | sort | xargs sha256sum > "$MAN" || { say "hashing failed"; echo "FAILED hashing $(date -Is)" > "$ST"; exit 1; }
say "manifest: $(wc -l < "$MAN") files, $(du -ch $DATA_LR3 $DATA_SIDE $DATA_D01 | tail -1 | cut -f1)"

echo "CODE $(date -Is)" > "$ST"
C=$(git rev-parse HEAD)
git archive --format=tar "$C" experiments/ecro_int132 experiments/ecro86 experiments/ecro_lr3_114c | ssh $H "mkdir -p ~/$R && cd ~/$R && tar xf - && echo $C > COMMIT" \
  || { say "code transfer failed"; echo "FAILED code $(date -Is)" > "$ST"; exit 1; }
say "code at commit $C staged in ~/$R"

echo "TRANSFER $(date -Is)" > "$ST"
stream() {  # stream NAME PATHS...
  local name="$1"; shift
  local t0; t0=$(date +%s)
  for attempt in 1 2; do
    if tar cf - "$@" | ssh $H "mkdir -p ~/$R && cd ~/$R && tar xf - 2>/dev/null"; then
      say "stream $name ok (attempt $attempt, $(( $(date +%s) - t0 )) s)"; return 0
    fi
    say "stream $name failed (attempt $attempt)"
  done
  return 1
}
stream lr3 $DATA_LR3 & A=$!
stream side $DATA_SIDE & B=$!
stream d01 $DATA_D01 & D=$!
ok=1
wait $A || ok=0
wait $B || ok=0
wait $D || ok=0
[ $ok = 1 ] || { echo "FAILED transfer $(date -Is)" > "$ST"; exit 1; }

echo "VERIFY $(date -Is)" > "$ST"
scp -q "$MAN" $H:$R/$P/xfer69_manifest.sha256 || { echo "FAILED manifest copy $(date -Is)" > "$ST"; exit 1; }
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
