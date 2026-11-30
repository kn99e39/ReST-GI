#!/usr/bin/env bash
# Polls LabServer69 GPU 0 (vislab70 excluded, see loop) every 10 min; exits when one has >= 18 GB free VRAM and <= 50 % utilisation on 3
# consecutive polls (and, for vislab70, >= 120 GB free /home). Execution helper for the WL116A move; it launches nothing.
LOG=/c/Projects/ReST-GI/results/ecro_sa116a/watch_gpu.log; declare -A ok
q='nvidia-smi -i 0 --query-gpu=memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits; df -BG --output=avail /home | tail -1'
while true; do
  for h in LabServer69; do  # vislab70 excluded: its freed /home space is promised to NeLT (2026-11-30)
    t=$h; [ $h = vislab70 ] && t=nd@100.115.109.101
    r=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $t "$q" 2>/dev/null | tr '\n' ' ')
    read tot used util disk <<< "$(echo "$r" | tr -d ',G')"
    free=$(( ${tot:-0} - ${used:-0} )); need_disk=0; [ $h = vislab70 ] && need_disk=120
    if [ -n "$tot" ] && [ $free -ge 18000 ] && [ ${util:-100} -le 50 ] && [ ${disk:-0} -ge $need_disk ]; then ok[$h]=$(( ${ok[$h]:-0} + 1 )); else ok[$h]=0; fi
    echo "$(date '+%F %T') $h free=${free}MiB util=${util}% disk=${disk}G streak=${ok[$h]}" >> $LOG
    if [ ${ok[$h]} -ge 3 ]; then echo "IDLE $h free=${free}MiB util=${util}% disk=${disk}G"; exit 0; fi
  done
  sleep 600
done
