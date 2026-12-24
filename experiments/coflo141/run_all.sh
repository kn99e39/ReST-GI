#!/usr/bin/env bash
# WL141 confirmatory runs (protocol section 5 of the worklog), one process at a time on the local GPU.
#   PY=<python> [PYTEST_LIB=<dir with pytest>] bash experiments/coflo141/run_all.sh <raw dir> <package dir>
# Each step writes <raw>/<step>.log and appends "<step> <exit code> <time>" to <raw>/status; a finished step is not
# repeated (its line in status has exit code 0), so the chain can be restarted.
set -u
RAW="$1"; PKG="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python}"
GEN="${GEN:-$ROOT/../ReST-GI/results/coflo139/phase_c/area_generator_final.pt}"
KER="${KER:-$ROOT/../ReST-GI/results/coflo139/phase_c/sss_kernel.pt}"
CACHE="${CACHE:-$ROOT/results/coflo141/lr3_meshes.npz}"
export PYTHONUTF8=1
mkdir -p "$RAW"
cd "$ROOT"
git rev-parse HEAD > "$RAW/revision.txt"; git status --porcelain -- coflo experiments/coflo141 tests >> "$RAW/revision.txt"
sha256sum "$CACHE" "$GEN" "$KER" >> "$RAW/revision.txt"
step() {
  local name="$1"; shift
  if grep -q "^$name 0 " "$RAW/status" 2>/dev/null; then return 0; fi
  echo "$name start $(date '+%F %T')" >> "$RAW/status"
  "$@" > "$RAW/$name.log" 2>&1
  local code=$?
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  return $code
}
step E6_regression "$PY" "$HERE/run_regression.py" --out "$RAW/regression" --pytest-path "${PYTEST_LIB:-}"
step E1_fixtures "$PY" "$HERE/run_fixtures.py" --out "$RAW/fixtures"
step E2_repr "$PY" "$HERE/run_repr.py" --out "$RAW/repr"
step E4_lr3_scene "$PY" "$HERE/run_lr3.py" scene --cache "$CACHE" --out "$RAW/lr3"
step E4_lr3_objects "$PY" "$HERE/run_lr3.py" objects --cache "$CACHE" --out "$RAW/lr3"
step E5_learned "$PY" "$HERE/run_learned.py" --out "$RAW/learned" --generator "$GEN" --kernel "$KER"
step E3_transport "$PY" "$HERE/run_transport.py" --out "$RAW/transport"
step E4_lr3_transport "$PY" "$HERE/run_lr3.py" transport --cache "$CACHE" --out "$RAW/lr3/transport"
step analyze "$PY" "$HERE/analyze141.py" --raw "$RAW" --out "$RAW"
step report "$PY" "$HERE/report141.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
