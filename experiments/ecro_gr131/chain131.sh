#!/usr/bin/env bash
# WL131 primary chain on LabServer69 (protocol gr131_v1). One detached chain; every stage skips an existing output, so a rerun
# resumes. Holds the TransGI admission lock for its duration (WL129A convention: running TransGI jobs continue, new ones wait).
# Launch: setsid nohup bash chain131.sh > logs/chain131A1.out 2>&1 < /dev/null &
set -Euo pipefail
# Amendment 1 (2026-12-14): rerun from the amendment deployment repoA1 into results/primaryA1; the stopped v1 run
# (repo, results/primary, its logs copied to results/primary/logs_stopped_v1) is preserved. Stages, scripts, arguments, gates unchanged.
w="$HOME/rest_gr131"; src="$w/repoA1/experiments/ecro_gr131"; P="$w/results/primaryA1"
cd "$w"; mkdir -p logs "$P"/{complete,contract,b1,wl126,h2sub,life,csa}
st="$w/logs/chain131A1.status"
exec {LK}>/tmp/transgi_admit.lock
echo "WAITING_LOCK $$ $(date -u +%FT%TZ)" > "$st"
flock "$LK"
echo "RUNNING $$ $(date -u +%FT%TZ)" > "$st"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > logs/chain131A1_gpu.csv 2>/dev/null &
smi=$!
release_window() {  # never leave TransGI paused: if the window was requested and not released, release it on any exit
  if [ -e "$w/logs/WL131_UNCONTENDED_REQUEST" ] && [ ! -e "$w/logs/WL131_UNCONTENDED_DONE" ]; then
    echo "DONE $(date -u +%FT%TZ) WL131 chain exited before the B1 timing stages completed; the GPU may be used again" > "$w/logs/WL131_UNCONTENDED_DONE"
    rm -f "$w/logs/WL131_UNCONTENDED_REQUEST"; echo "UNCONTENDED_WINDOW_RELEASED_ON_EXIT $(date -u +%FT%TZ)" >> "$st"
  fi
}
trap 'kill $smi 2>/dev/null; kill ${wapps:-0} 2>/dev/null; release_window' EXIT
trap 'exit 143' TERM INT HUP
SEEDS="1310001 1310002 1310003 1310004 1310005 1310006 1310007 1310008"
CSEEDS=$(seq 1319001 1319032 | tr '\n' ' ')
stage() {  # stage NAME OUTPUT SCRIPT ARGS...
  local name=$1 out=$2; shift 2
  if [ -e "$out" ]; then echo "skip $name ($out exists)" >> logs/chain131A1.out; return 0; fi
  echo "STAGE $name $(date -u +%FT%TZ)" >> "$st"
  bash "$src/run131.sh" "$name" "$@" || true
  echo "  $name -> $(cat "$w/logs/$name.status")" >> "$st"
}
# 1. C2 / C6 (complete)
for c in H1 H2 H3 lr3 bmw R1; do stage "complete_b1_$c" "$P/complete/complete_b1_$c.json" devb1_131.py "$P/complete/complete_b1_$c.json" "$c" 1024; done
for t in N5 N7 E2_T0 E2_T1; do stage "complete_wl126_$t" "$P/complete/complete_wl126_$t.json" dev131_126.py "$P/complete/complete_wl126_$t.json" "$t" 1024 1310001; done
if ! (cd "$src" && "$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python" gate131.py complete "$P/complete" > "$w/logs/gate_complete.json"); then
  echo "STOPPED gate complete $(date -u +%FT%TZ)" >> "$st"; exit 0; fi
# 2. C4 / C5 (contract)
for c in H1 lr3 bmw; do stage "contract_$c" "$P/contract/contract_$c.json" contract131.py "$c" "$P/contract" --seeds $CSEEDS --n-eval 256; done
if ! (cd "$src" && "$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python" gate131.py contract "$P/contract" > "$w/logs/gate_contract.json"); then
  echo "STOPPED gate contract $(date -u +%FT%TZ)" >> "$st"; exit 0; fi
# 3. GR-H1 / H2 / H5 on B1-Q (equal budget + ladder)
# Amendment 1 execution condition (owner 2026-12-14): the B1 stages carry the GR-H5 times, so they run in an uncontended
# window. The chain posts logs/WL131_UNCONTENDED_REQUEST (TransGI was asked to pause its GPU work when it appears), waits
# until the GPU is idle (utilisation <= 5 % on 4 samples 15 s apart while this chain itself is idle), records the other
# compute processes during the window, and posts logs/WL131_UNCONTENDED_DONE afterwards. Results do not depend on it.
if [ ! -e "$P/b1/DONE_window" ]; then
  echo "REQUEST $(date -u +%FT%TZ) WL131 B1 timing stages need the LabServer69 GPU uncontended" > "$w/logs/WL131_UNCONTENDED_REQUEST"
  rm -f "$w/logs/WL131_UNCONTENDED_DONE"
  echo "WAITING_UNCONTENDED $(date -u +%FT%TZ)" >> "$st"
  idle=0
  while [ $idle -lt 4 ]; do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${u:-100}" -le 5 ]; then idle=$((idle+1)); else idle=0; fi
    sleep 15
  done
  echo "UNCONTENDED_WINDOW_START $(date -u +%FT%TZ)" >> "$st"
  ( while :; do echo "$(date -u +%FT%TZ) $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"; sleep 60; done ) > "$w/logs/chain131A1_window_apps.log" 2>&1 &
  wapps=$!
fi
for c in H1 H2 H3 R1 lr3 bmw; do stage "b1_$c" "$P/b1/b1_$c.json" run_b1_131.py "$c" "$P/b1" --seeds $SEEDS --n-eval 1024 \
  --kappa-dense 512 --budgets 512 256 128 --cap 1024 --table-seed 131410 --dense-seed 131710 --eval-seed 131600 --tmax 64; done
if [ ! -e "$P/b1/DONE_window" ]; then
  kill "${wapps:-0}" 2>/dev/null || true
  touch "$P/b1/DONE_window"
  echo "UNCONTENDED_WINDOW_END $(date -u +%FT%TZ)" >> "$st"
  echo "DONE $(date -u +%FT%TZ) WL131 B1 timing stages finished; the GPU may be used again" > "$w/logs/WL131_UNCONTENDED_DONE"
  rm -f "$w/logs/WL131_UNCONTENDED_REQUEST"
fi
# 4. GR-H1 / H2 / H5 on the WL126 fixtures (E2 dense requalified with 144 banks)
stage wl126_N5 "$P/wl126/wl126_N5.json" run126_131.py N5 "$P/wl126" --seeds $SEEDS --dense-total 64
stage wl126_N7 "$P/wl126/wl126_N7.json" run126_131.py N7 "$P/wl126" --seeds $SEEDS --dense-total 64
stage wl126_E2_T0 "$P/wl126/wl126_E2_T0.json" run126_131.py E2_T0 "$P/wl126" --seeds $SEEDS --dense-total 144
stage wl126_E2_T1 "$P/wl126/wl126_E2_T1.json" run126_131.py E2_T1 "$P/wl126" --seeds $SEEDS --dense-total 144
# 5. GR-H3 / H6-K2 (frozen WL126D H2 consumer; resumable per view)
stage h2sub "$P/h2sub/DONE" h2sub131.py "$P/h2sub" --seeds $SEEDS
[ "$(cut -d' ' -f1 "$w/logs/h2sub.status")" = DONE ] && touch "$P/h2sub/DONE"
# 6. GR-H4 lifecycle (resumable per edit)
for c in H1 H2 H3 R1 lr3 bmw; do stage "life_$c" "$P/life/DONE_$c" lifecycle131.py "$c" "$P/life" --seed 1310101
  [ "$(cut -d' ' -f1 "$w/logs/life_$c.status")" = DONE ] && touch "$P/life/DONE_$c"; done
# 7. Task C CSA audit
for spec in "bmw T0" "bmw wheel_lift 0" "lr3 T0" "lr3 sofa_consecutive 0" "R1 T0" "R1 mover_sequence 0"; do
  set -- $spec; c=$1
  if [ "$2" = T0 ]; then stage "csa_$c" "$P/csa/csa_$c.json" csa131.py "$c" "$P/csa" --seeds 1310001 1310002 --n-eval 512
  else stage "csa_${c}_$2_$3" "$P/csa/csa_${c}_$2_$3.json" csa131.py "$c" "$P/csa" --seeds 1310001 1310002 --n-eval 512 --pose "$2" "$3"; fi
done
echo "DONE $(date -u +%FT%TZ)" >> "$st"
