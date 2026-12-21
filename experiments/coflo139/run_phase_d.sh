#!/bin/bash
# WL139 Stage 2 Phase D confirmatory chain (protocol_phase_d.json), on the local RTX 5080, in two lanes (below). Each
# step is rerun up to three times on failure; a fourth failure is recorded and the chain continues with the next step.
# Every step skips work whose output exists, so a relaunch resumes the chain. Status: <out>/run.status, logs: <out>/logs/.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
PY=./external/8dna26/.venv-cu128/Scripts/python.exe
OUT=results/coflo139/phase_d
mkdir -p "$OUT/logs"
STATUS="$OUT/run.status"
echo "START $(date -Is) $(git rev-parse HEAD)" >> "$STATUS"

step() {
  local name=$1; shift
  for attempt in 1 2 3 4; do
    echo "RUN $name attempt $attempt $(date -Is)" >> "$STATUS"
    if "$PY" -u -B "$@" > "$OUT/logs/$name.attempt$attempt.log" 2>&1; then
      echo "OK $name $(date -Is)" >> "$STATUS"
      return 0
    fi
    echo "FAIL $name attempt $attempt $(date -Is)" >> "$STATUS"
  done
  echo "STOPPED $name" >> "$STATUS"
}

D=experiments/coflo139/phase_d.py
R=experiments/coflo139/requalify_i5.py
references() {                    # second lane; the WL84 references are host-bound (Mitsuba BSDF walk, low GPU load)
  for v in coat:test83_iid_1_L2 coat:test83_iid_1_L2@B coat:test83_iid_0_L2 coat:test83_hard_1_L1 \
           area:baseline area:baseline@B area:light_moved area:sphere_moved near:0 near:0@B near:1 sss:0 sss:0@B sss:2; do
    step "reference_$(echo "$v" | tr ':@' '__')" "$D" reference "$v"
  done
}
step accounting "$D" accounting
# The references run beside the steps whose timings are not accounting rows (the coat and area sequences, the
# dielectric step and the I5 requalification). The groups, whose timings are, run alone after both lanes have joined;
# so do the near and sss sequences, whose memory would not fit beside a reference.
references &
REFS=$!
for s in diffuse_to_glossy glossy_to_diffuse glossy_to_glossy transmission_to_diffuse; do
  step "sequence_$s" "$D" sequence "$s"
done
step dielectric "$D" dielectric
if [ ! -f results/coflo139/i5_requalify/comparison.json ]; then
  for w in S128 L132; do
    step "requalify_${w}_maps" "$R" "$w" maps
    step "requalify_${w}_readout" "$R" "$w" readout
  done
  step requalify_compare "$R" compare
fi
wait "$REFS"
echo "JOINED references $(date -Is)" >> "$STATUS"
for s in near_mirror_to_glossy surface_medium_surface; do step "sequence_$s" "$D" sequence "$s"; done
for g in coat_iid_1 coat_iid_0 coat_hard_1 near sss area; do step "group_$g" "$D" group "$g"; done
step score experiments/coflo139/phase_d_score.py
echo "DONE $(date -Is)" >> "$STATUS"
