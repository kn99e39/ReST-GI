#!/bin/bash
# together.sh LOG SECONDS STEP..: several programs of this folder one after the other while this holds the GPU lock ONCE (a launch may wait half an hour in the queue of five agents: fewer launches, fewer waits),
# each in a process of its own under a bound on its memory. STEP: "NEED:script.py arg arg" (NEED: the seconds the step is expected to take) or "@FILE" (the steps that FILE lists, one a line, if it is there).
# A step that the time left of SECONDS does not hold (NEED, or what the last step of the same script and scene took and 15 % more) is not begun: it is written to results/coflo178/LOG.left, so that no program
# is cut off by the limit while it writes its rows. The package coflo is that of the checkout this file lies in.
H=$(cd "$(dirname "$0")" && pwd -W); R=$(cd "$H/../.." && pwd -W); M=C:/Projects/ReST-GI; O=$M/results/coflo178
if [ "$1" = "--inside" ]; then
  N=$2; T=$3; shift 3; t0=$EPOCHSECONDS; declare -A last; steps=()
  for s in "$@"; do
    if [ "${s:0:1}" = "@" ]; then [ -f "${s:1}" ] && while IFS= read -r x; do [ -n "$x" ] && steps+=("$x"); done < "${s:1}"; else steps+=("$s"); fi
  done
  for s in "${steps[@]}"; do
    need=${s%%:*}; cmd=${s#*:}; read -r -a w <<< "$cmd"; key="${w[0]} ${w[1]}"
    was=${last[$key]:-0}; [ $((was * 115 / 100)) -gt "$need" ] && need=$((was * 115 / 100))
    gone=$((EPOCHSECONDS - t0))
    if [ $((gone + need)) -gt "$T" ]; then echo "== NOT BEGUN ($gone s gone, $need s needed, $T s in all): $cmd"; echo "$s" >> "$O/$N.left"; continue; fi
    echo "== $cmd $(date +%T)"; a=$EPOCHSECONDS
    $M/external/8dna26/.venv-cu128/Scripts/python.exe $M/results/coflo150a/capped.py 30 "$H/${w[0]}" "${w[@]:1}"; echo "== exit $? after $((EPOCHSECONDS - a)) s: $cmd"
    last[$key]=$((EPOCHSECONDS - a))
  done
  exit 0
fi
mkdir -p $O; cd "$R"; export PYTHONUTF8=1 MI_DEFAULT_VARIANT=cuda_ad_rgb PYTHONPATH="$R"; N=$1; L=$O/$1.log; T=$2; shift 2; rm -f "$O/$N.left"
bash $M/results/coflo150a/gpu.sh -t $T bash "$H/together.sh" --inside $N $((T - 20)) "$@" > $L 2>&1 < /dev/null; echo "exit $?" >> $L
