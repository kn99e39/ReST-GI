#!/bin/bash
# WL144 on vislab70, host GPU 0, after chain70e.sh: tests of the merged package (repo_atlas), three at a time.
#   setsid nohup bash chain70f.sh </dev/null >/dev/null 2>&1 &
set -u
W=/ssd/nd/rest_coflo144
cd "$W/repo_atlas" || exit 1
until [ -f "$W/chain_e.status" ] && grep -q "DONE-E" "$W/chain_e.status" || ! pgrep -f "bash chain70e.sh" >/dev/null; do sleep 20; done
exec 9>"$W/chain.lock"; flock 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 COFLO144_LEGO=$W/results/coflo144/lego COFLO144_DATA=$W OMP_NUM_THREADS=4
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
L=$W/logs/tests_atlas; mkdir -p "$L"
say(){ echo "$(date '+%F %T') $*" >> "$W/chain_f.status"; }
export PY L
one(){ if timeout -k 20 1500 "$PY" -m unittest "$1" >"$L/$1.log" 2>&1 </dev/null; then echo "$(date '+%F %T') OK $1 $(grep ^Ran "$L/$1.log")"; else echo "$(date '+%F %T') FAIL $1 $(grep -E '^(Ran|FAILED)' "$L/$1.log" | tr '\n' ' ')"; fi; }
export -f one
say "CHAIN-F pid $$"
ls tests/test_coflo_*.py | sed 's#/#.#; s#\.py$##' | xargs -P 3 -I{} bash -c 'one {}' >> "$W/chain_f.status"
say "DONE-F"
