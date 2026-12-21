#!/bin/bash
# WL139 Phase D execution helper (no protocol change): renders the near and sss references of run_phase_d.sh's
# reference lane in parallel with that lane's area references, in the reverse of the lane's order, with the same
# command (phase_d.py reference <view>). The lane skips a reference whose output exists. To avoid two renders of
# one view, the helper starts no reference once the lane has started it or has reached its last area reference.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
PY=./external/8dna26/.venv-cu128/Scripts/python.exe
OUT=results/coflo139/phase_d
STATUS="$OUT/run.status"
echo "HELPER START $(date -Is) $(git rev-parse HEAD)" >> "$STATUS"
for v in sss:2 sss:0@B sss:0 near:1 near:0@B near:0; do
  name="reference_$(echo "$v" | tr ':@' '__')"
  if grep -q "^RUN $name \|^RUN reference_area_sphere_moved " "$STATUS"; then
    echo "HELPER STOP before $name (lane reached it) $(date -Is)" >> "$STATUS"
    break
  fi
  echo "HELPER RUN $name $(date -Is)" >> "$STATUS"
  if "$PY" -u -B experiments/coflo139/phase_d.py reference "$v" > "$OUT/logs/$name.helper.log" 2>&1; then
    echo "HELPER OK $name $(date -Is)" >> "$STATUS"
  else
    echo "HELPER FAIL $name $(date -Is)" >> "$STATUS"
  fi
done
echo "HELPER DONE $(date -Is)" >> "$STATUS"
