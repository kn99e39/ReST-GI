#!/bin/bash
# restir_stage.sh <choose|main> [scene ..]: Falcor's runs of one stage. The scenes make their shaders and images two at a time; the times follow one after another, each alone on the card
R=C:/Projects/Baseline_Benchmark; r=/c/Projects/Baseline_Benchmark; S=$1; cd "$(dirname "$0")/../restirpt_enhanced" || exit 1
root() { [ "$1" = lr3 ] && echo "$R/lr3m" || echo "$R"; }
rm -f $r/go_* $r/lr3m/go_* $r/idle_* $r/lr3m/idle_*
say() { echo "$(date '+%F %T') $*"; }
pair() {
  for s in "$@"; do : > $r/falcor_${S}_$s.log; say "$s begins";          # (an old log would answer for the new run)
    bash falcor_batch.sh "$(root $s)" "$(root $s)/plan_restir_$S.jsonl" $s > $r/falcor_${S}_$s.log 2>&1 & done
  for s in "$@"; do until grep -aq "ready to be timed\|nothing to do\|^Traceback" $r/falcor_${S}_$s.log; do sleep 2; done; say "$s has its images"; done
  for s in "$@"; do touch "$(root $s)/go_$s"; until grep -aq " done$\|nothing to do\|^Traceback" $r/falcor_${S}_$s.log; do sleep 2; done; say "$s is timed"; done
  wait
}
if [ -n "$2" ]; then pair "${@:2}"; else pair ship dining; pair pillars lr3; pair floor; fi
say "Falcor's stage $S ends"
