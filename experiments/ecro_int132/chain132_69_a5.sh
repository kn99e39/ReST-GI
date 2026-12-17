#!/usr/bin/env bash
# WL132 Amendment 5 (execution only; protocol/amendment5_132.json): the remaining LabServer69 LR3 runs on two GPU workers.
# Replaces the scheduling tail of chain132_69.sh, whose two bash processes are stopped by apply_a5_69.sh WITHOUT touching the
# running training process (scalar s13201). Scientific settings, commands, seeds, output folders and resume rules are those of
# chain132_69.sh (LR3COMMON verbatim); only concurrency changes.
#   worker 1: waits for the inherited scalar s13201 process (pid $1), records it, then takes jobs from the queue
#   worker 2: starts h2 s13201 (resume from its 3,000-step probe checkpoint) at once, then takes jobs from the queue
#   queue (in order): C_scalar_s13202, C_h2_s13202
#   throughput check after 45 min: S = 1.53 / s_scalar + 2.83 / s_h2 (s/step measured on both concurrent runs over the last
#   20 min; 1.53 / 2.83 = the alone rates measured before the amendment). If S < 1.10, single-worker mode: no job is started on
#   a second worker from then on (running jobs are not stopped).
# At the end chain69.status = DONE (the local phase-2 waiter keys on it).
set -uo pipefail
INHERIT_PID=${1:?usage: chain132_69_a5.sh <pid of the running scalar s13201 train132 process>}
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/nd/NeuralShaderDemo/external/relightable-neural-assets/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
P=results/int132/primary
OUT="$REPO/$P"
ST="$OUT/chain69.status"; LOG="$OUT/chain69.log"; REC="$OUT/steps69.tsv"
A5="$OUT/a5"; mkdir -p "$A5"
Q="$A5/queue.txt"; LK="$A5/queue.lock"; SINGLE="$A5/single_worker"
cd "$REPO"
echo "RUNNING a5_two_workers $(date -Is) pid $$" > "$ST"
echo "$(date -Is) BEGIN WL132 Amendment 5 two-worker tail (pid $$, inherited scalar s13201 pid $INHERIT_PID)" >> "$LOG"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 >> "$OUT/gpu69_5s.csv" 2>/dev/null &
GPULOG=$!
trap 'kill $GPULOG 2>/dev/null' EXIT
run() {
  local label="$1"; shift
  local lf="$OUT/logs69/$label.log" t0; t0=$(date -Is)
  echo "$t0 BEGIN $label: $*" >> "$LOG"
  "$PY" -B "$@" >> "$lf" 2>&1
  local rc=$?
  echo "$(date -Is) END rc=$rc $label" >> "$LOG"
  { grep -E "Traceback|Error" "$lf" | tail -3 >> "$LOG"; } || true
  printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$t0" "$(date -Is)" >> "$REC"
  return $rc
}
train() {   # exit 0 = completed, 3 = TEST_STOP at --stop-at
  run "$@"; local rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then echo "$(date -Is) TRAIN_FAILED $1 rc=$rc" >> "$LOG"; return 1; fi
  return 0
}
LR3COMMON=(--data results/ecro_lr3_114a/primary/data --relation results/int132/relation132_lr3.pt --sidecar-root $P/lr3_sidecar --depth F --recipe VDEN --steps 24000 --val-every 1000 --ckpt-every 1000 --stop-dead 1000)
job() {     # job label -> train invocation (identical to chain132_69.sh)
  case "$1" in
    C_scalar_s13202) train C_scalar_s13202 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm scalar --seed 13202 --out $P/train/lr3_scalar_s13202 ;;
    C_h2_s13201)     train C_h2_s13201 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13201 --out $P/train/lr3_h2_s13201 ;;
    C_h2_s13202)     train C_h2_s13202 experiments/ecro_int132/train132.py train "${LR3COMMON[@]}" --arm h2 --seed 13202 --out $P/train/lr3_h2_s13202 ;;
    *) echo "$(date -Is) unknown job $1" >> "$LOG"; return 1 ;;
  esac
}
pop() {     # atomically take the next queued job (empty when none)
  until mkdir "$LK" 2>/dev/null; do sleep 1; done
  local j; j=$(head -1 "$Q" 2>/dev/null); [ -n "$j" ] && sed -i 1d "$Q"
  rmdir "$LK"; echo "$j"
}
[ -f "$Q" ] || printf 'C_scalar_s13202\nC_h2_s13202\n' > "$Q"

worker() {  # $1 = worker id, $2 = first job ('' = none), $3 = 1 if this worker obeys single-worker mode
  local w=$1 first=$2 obey=$3 j
  [ -n "$first" ] && job "$first"
  while :; do
    if [ "$obey" = 1 ] && [ -e "$SINGLE" ]; then echo "$(date -Is) worker $w stops (single-worker mode)" >> "$LOG"; return 0; fi
    j=$(pop); [ -z "$j" ] && return 0
    echo "$(date -Is) worker $w takes $j" >> "$LOG"
    job "$j"
  done
}

# worker 1: the inherited scalar s13201 process
(
  t0=$(date -Is)
  while kill -0 "$INHERIT_PID" 2>/dev/null; do sleep 30; done
  rc=$("$PY" -c "import json;print(0 if json.load(open('$P/train/lr3_scalar_s13201/training.json')).get('status')=='completed' else 1)" 2>/dev/null || echo 1)
  echo "$(date -Is) END rc=$rc C_scalar_s13201 (inherited process $INHERIT_PID, started by chain132_69.sh)" >> "$LOG"
  printf '%s\t%s\t%s\t%s\n' "C_scalar_s13201" "$rc" "inherited:$t0" "$(date -Is)" >> "$REC"
  worker 1 "" 1
) &
W1=$!
# worker 2: h2 s13201 now (never obeys single-worker mode: it is the remaining serial worker)
( worker 2 C_h2_s13201 0 ) &
W2=$!

# throughput check (45 min after start, rates over the last 20 min)
(
  sleep 2700
  S=$("$PY" - <<EOF 2>>"$LOG"
import json, time
def rate(d):
    L=[json.loads(l) for l in open(d+'/steps.jsonl') if l.strip()]
    L=[r for r in L if 't' in r]
    k=max([i for i in range(1,len(L)) if L[i]['t'] < L[i-1]['t']] or [0])   # 't' restarts at a resume: last segment only
    L=L[k:]
    if len(L) < 2: return None
    end=L[-1]; win=[r for r in L if r['t'] >= end['t'] - 1200]
    a=win[0]
    return (end['t']-a['t'])/max(end['step']-a['step'],1) if end['step']>a['step'] else None
s1=rate('$P/train/lr3_scalar_s13201'); s2=rate('$P/train/lr3_h2_s13201')
S=(1.53/s1 if s1 else 0)+(2.83/s2 if s2 else 0)
json.dump({'s_scalar':s1,'s_h2':s2,'S':S,'rule':'S < 1.10 -> single-worker mode'},open('$A5/throughput_check.json','w'))
print(S)
EOF
)
  echo "$(date -Is) A5 throughput check S=$S (rule: < 1.10 -> single-worker mode)" >> "$LOG"
  "$PY" -c "import sys;sys.exit(0 if float('$S' or 0) < 1.10 else 1)" && touch "$SINGLE" && echo "$(date -Is) single-worker mode set" >> "$LOG"
) &
wait $W1 $W2
echo "DONE $(date -Is)" > "$ST"
echo "$(date -Is) END WL132 LabServer69 training chain (Amendment 5 tail)" >> "$LOG"
