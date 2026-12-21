#!/bin/bash
# WL139 Phase D execution helper 2 (no protocol change): renders area:sphere_moved, the last area reference of
# run_phase_d.sh's reference lane, beside that lane's other area references (host-bound, low GPU load), with the
# same command. The lane skips a reference whose output exists; the helper does not start once the lane has.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
PY=./external/8dna26/.venv-cu128/Scripts/python.exe
OUT=results/coflo139/phase_d
STATUS="$OUT/run.status"
echo "HELPER2 START $(date -Is) $(git rev-parse HEAD)" >> "$STATUS"
for v in area:sphere_moved; do
  name="reference_$(echo "$v" | tr ':@' '__')"
  if grep -q "^RUN $name \|^RUN reference_area_sphere_moved " "$STATUS"; then
    echo "HELPER2 STOP before $name (lane reached it) $(date -Is)" >> "$STATUS"
    break
  fi
  echo "HELPER2 RUN $name $(date -Is)" >> "$STATUS"
  if "$PY" -u -B experiments/coflo139/phase_d.py reference "$v" > "$OUT/logs/$name.helper2.log" 2>&1; then
    echo "HELPER2 OK $name $(date -Is)" >> "$STATUS"
  else
    echo "HELPER2 FAIL $name $(date -Is)" >> "$STATUS"
  fi
done
echo "HELPER2 DONE $(date -Is)" >> "$STATUS"
