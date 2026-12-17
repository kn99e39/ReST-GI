#!/usr/bin/env bash
# Applies WL132 Amendment 5 on LabServer69 (run locally, only after owner approval and the freeze commit):
#  1) copies chain132_69_a5.sh into the staged repo and checks its sha256;
#  2) stops the two bash processes of chain132_69.sh and its nvidia-smi logger, NOT the running train132 process;
#  3) launches chain132_69_a5.sh detached (setsid nohup) with the pid of the running scalar s13201 process.
set -euo pipefail
R=C:/Projects/ReST-GI; cd "$R"
F=experiments/ecro_int132/chain132_69_a5.sh
H=$(tr -d '\r' < $F | sha256sum | cut -c1-64)
tr -d '\r' < $F | ssh LabServer69 "cat > ~/rest_int132/repo/$F && chmod +x ~/rest_int132/repo/$F"
ssh LabServer69 bash -s "$H" <<'REMOTE'
set -euo pipefail
H=$1; cd ~/rest_int132/repo
[ "$(sha256sum experiments/ecro_int132/chain132_69_a5.sh | cut -c1-64)" = "$H" ] || { echo "sha mismatch"; exit 2; }
MAIN=$(pgrep -f '^bash experiments/ecro_int132/chain132_69.sh' | sort -n | head -1)
SUB=$(pgrep -P "$MAIN" -f '^bash experiments/ecro_int132/chain132_69.sh' || true)
TR=$(pgrep -f 'train132.py train .*--arm scalar --seed 13201 .*lr3_scalar_s13201' | head -1)
MON=$(pgrep -P "$MAIN" nvidia-smi || true)
echo "main=$MAIN sub=$SUB train=$TR monitor=$MON"
[ -n "$MAIN" ] && [ -n "$SUB" ] && [ -n "$TR" ] || { echo "process layout not as expected"; exit 3; }
[ "$(ps -o ppid= -p $TR | tr -d ' ')" = "$SUB" ] || { echo "train process is not a child of the subshell"; exit 3; }
kill -TERM "$SUB" "$MAIN"; [ -n "$MON" ] && kill -TERM $MON || true
sleep 3
kill -0 "$TR" && echo "train process $TR still running" || { echo "TRAIN PROCESS LOST"; exit 4; }
echo "$(date -Is) Amendment 5: chain132_69.sh bash processes $MAIN / $SUB stopped (train process $TR kept)" >> results/int132/primary/chain69.log
mkdir -p results/int132/primary/a5
setsid nohup bash experiments/ecro_int132/chain132_69_a5.sh "$TR" > results/int132/primary/a5/chain.out 2>&1 < /dev/null &
sleep 5; cat results/int132/primary/chain69.status; tail -3 results/int132/primary/chain69.log
REMOTE
