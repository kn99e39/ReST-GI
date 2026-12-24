#!/usr/bin/env bash
# WL141A confirmatory runs (protocol section 5 of the worklog), one process at a time on the local GPU.
#   PY=<python> bash experiments/coflo141a/run_all.sh <raw dir> <package dir>
# Each step writes <raw>/<step>.log and appends "<step> <exit code> <time>" to <raw>/status; a finished step is not
# repeated (its line in status has exit code 0), so the chain can be restarted.
set -u
RAW="$1"; PKG="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python}"
CACHE="${CACHE:-$ROOT/results/coflo141a/cache}"
export PYTHONUTF8=1
mkdir -p "$RAW"
cd "$ROOT"
git rev-parse HEAD > "$RAW/revision.txt"; git status --porcelain -- coflo experiments/coflo141 experiments/coflo141a tests >> "$RAW/revision.txt"
sha256sum "$CACHE/lr3.npz" "$CACHE/bmw27.npz" "$CACHE/spaceship.npz" >> "$RAW/revision.txt"
step() {
  local name="$1"; shift
  if grep -q "^$name 0 " "$RAW/status" 2>/dev/null; then return 0; fi
  echo "$name start $(date '+%F %T')" >> "$RAW/status"
  "$@" > "$RAW/$name.log" 2>&1
  local code=$?
  echo "$name $code $(date '+%F %T')" >> "$RAW/status"
  return $code
}
step E6_regression "$PY" "$HERE/run_regression.py" --out "$RAW/regression"
step E0_audit "$PY" "$HERE/uv_audit.py" "$RAW/audit" lr3 bmw27 spaceship
step E1_controls "$PY" "$HERE/run_controls.py" --out "$RAW/controls"
step E2_sphere "$PY" "$HERE/run_objects.py" sphere --out "$RAW/objects"
step E3_objects "$PY" "$HERE/run_objects.py" objects --out "$RAW/objects"
step E4_scene_lr3 "$PY" "$HERE/run_scene.py" --scene lr3 --out "$RAW/scene"
step E4_scene_bmw27 "$PY" "$HERE/run_scene.py" --scene bmw27 --out "$RAW/scene"
step E5_room_cushion "$PY" "$HERE/run_room.py" --room cushion --out "$RAW/room/cushion"
step E5_room_sofa "$PY" "$HERE/run_room.py" --room sofa --out "$RAW/room/sofa"
step analyze "$PY" "$HERE/analyze141a.py" --raw "$RAW" --out "$RAW"
step report "$PY" "$HERE/report141a.py" --raw "$RAW" --out "$PKG"
echo "chain end $(date '+%F %T')" >> "$RAW/status"
