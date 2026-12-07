#!/bin/bash
# WL118C Stage A chain (LabServer69; detached with setsid; resumable: a run with result.json is skipped).
# Two queues on one GPU: LR3 (starts at once) and BMW27 (waits for the relayed dataset, verifies its sha256 manifest first).
# Ends with the same-state transplant probe and STAGEA_DONE; any failure writes FAILED.
set -E -o pipefail
B=$HOME/rest_stab118c; C=$B/repo/experiments/ecro_stab118c; R=$B/results/stageA; mkdir -p $R/logs
PY=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
DB=$B/bmw/primary/data; DL=$HOME/rest_wl114b/data_lr3/data; H=$HOME/rest_wl114c/results/VDEN
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
log() { echo "$(date -u +%FT%TZ) $*" >> $R/logs/chain.log; }
fail() { log "FAILED $*"; touch $R/FAILED; exit 1; }
CK=40,55,65,75,90,150,300,600,1000
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 >> $R/logs/gpu.log 2>&1 &
GL=$!
trap 'kill $GL 2>/dev/null' EXIT
log "chainA start commit $(cat $B/repo/COMMIT)"

run() {   # name, train118c args...
  local n=$1; shift
  [ -f $R/$n/result.json ] && { log "skip $n"; return 0; }
  rm -rf $R/$n
  log "start $n"
  $PY -B $C/train118c.py --out $R/$n "$@" > $R/logs/$n.log 2>&1 || fail "run $n rc=$?"
  log "done $n $(grep -o '"status": "[A-Za-z_0-9]*"' $R/$n/result.json)"
}

lr3_queue() {
  run A1_lr3_128_s10202 --scene lr3 --data $DL --seed 10202 --items all --kunit 1 --steps 1000 --ckpt-steps $CK
  $PY -B $C/auth118c.py $R/A1_lr3_128_s10202/steps.jsonl $H/F_10202/steps.jsonl $R/auth_lr3_10202.json >> $R/logs/auth.log 2>&1 || fail auth
  log "auth 10202 $(cat $R/auth_lr3_10202.json | tr -d '\n ')"
  for s in 10203 10208; do
    run A1_lr3_128_s$s --scene lr3 --data $DL --seed $s --items all --kunit 1 --steps 1000
    $PY -B $C/auth118c.py $R/A1_lr3_128_s$s/steps.jsonl $H/F_$s/steps.jsonl $R/auth_lr3_$s.json >> $R/logs/auth.log 2>&1 || fail auth
    log "auth $s $(cat $R/auth_lr3_$s.json | tr -d '\n ')"
  done
  for s in 10202 10203 10208; do
    run A1_lr3_12_s$s --scene lr3 --data $DL --seed $s --items 12 --kunit 1 --steps 1000
  done
  run A1_lr3_128_krule_s10202 --scene lr3 --data $DL --seed 10202 --items all --kunit rule --steps 1000
  [ -f $R/stats_lr3.json ] || $PY -B $C/stats118c.py lr3 $DL 1 $R/stats_lr3.json all > $R/logs/stats_lr3.log 2>&1 || fail stats_lr3
  log "lr3 queue done"
}

bmw_wait_and_verify() {
  local t=0
  until [ "$(ls $DB/train 2>/dev/null | wc -l)" = 128 ] && [ "$(ls $DB/val 2>/dev/null | wc -l)" = 16 ] && [ -f $DB/test/g000.npz ] && \
        $PY -B - $DB $C/protocol/bmw_data_sha256.txt <<'EOF'
import os, sys
root, man = sys.argv[1], sys.argv[2]
base = os.path.dirname(os.path.dirname(root))
ok = all(os.path.exists(os.path.join(base, p)) and os.path.getsize(os.path.join(base, p)) == int(sz) for _, sz, p in (l.split('  ') for l in open(man).read().splitlines()))
sys.exit(0 if ok else 1)
EOF
  do
    sleep 60; t=$((t + 60)); [ $t -gt 14400 ] && fail "bmw data did not arrive"
  done
  sleep 30
  [ -f $R/bmw_data_sha256_server.txt ] || $PY -B $C/hash118c.py $B/bmw primary/data $R/bmw_data_sha256_server.txt 14 >> $R/logs/hash.log 2>&1 || fail hash
  diff -q $R/bmw_data_sha256_server.txt $C/protocol/bmw_data_sha256.txt > /dev/null || fail "bmw sha256 mismatch"
  log "bmw data verified (150 files, sha256 = manifest)"
}

bmw_queue() {
  bmw_wait_and_verify
  run A1_bmw128_s10202 --scene bmw --data $DB --seed 10202 --items all --kunit rule --steps 1000 --ckpt-steps $CK
  KB=$($PY -c "import json; print(repr(json.load(open('$R/A1_bmw128_s10202/meta.json'))['k']))")
  log "bmw k (rule, 128 items) = $KB"
  run D_bmw_scalefree   --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --loss-arm scale_free
  run D_bmw_headrms     --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --arm head_rmsnorm
  run D_bmw_trunkfrozen --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --arm trunk_frozen
  run D_bmw_nogm        --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --arm no_gm
  run D_bmw_nomsg       --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --arm no_msg
  run D_bmw_adamreset90 --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --resume $R/A1_bmw128_s10202/ckpt_00090.pt --adam-reset
  run D_bmw_adamreset65 --scene bmw --data $DB --seed 10202 --items all --kunit $KB --steps 600 --resume $R/A1_bmw128_s10202/ckpt_00065.pt --adam-reset
  run A1_bmw12_s10202   --scene bmw --data $DB --seed 10202 --items 12 --kunit rule --steps 1000
  run A1_bmw128_s10203  --scene bmw --data $DB --seed 10203 --items all --kunit $KB --steps 1000
  run A1_bmw128_s10208  --scene bmw --data $DB --seed 10208 --items all --kunit $KB --steps 1000
  run A1_bmw128_k1_s10202 --scene bmw --data $DB --seed 10202 --items all --kunit 1 --steps 1000
  [ -f $R/stats_bmw.json ] || $PY -B $C/stats118c.py bmw $DB $KB $R/stats_bmw.json all > $R/logs/stats_bmw.log 2>&1 || fail stats_bmw
  log "bmw queue done"
}

lr3_queue & PL=$!
bmw_queue & PB=$!
wait $PL || fail "lr3 queue"
wait $PB || fail "bmw queue"
[ -f $R/probe_transplant.json ] || $PY -B $C/probe118c.py $R/probe_transplant.json bmw=$DB=$R/A1_bmw128_s10202 lr3=$DL=$R/A1_lr3_128_s10202 \
  > $R/logs/probe.log 2>&1 || fail probe
touch $R/STAGEA_DONE
log "STAGEA_DONE"
