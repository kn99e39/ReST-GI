#!/usr/bin/env bash
# Stop any WL118J chain / measure / its GPU logger by pid (no pattern kill of the caller), then start the given stage.
W="$HOME/rest_mis118j"
for p in $(pgrep -u "$USER" -f mis118j.py) $(pgrep -u "$USER" -f chain118j.sh); do
  [ "$p" = "$$" ] || [ "$p" = "$PPID" ] || kill "$p" 2>/dev/null
done
for p in $(pgrep -u "$USER" -x nvidia-smi); do
  tr '\0' ' ' < /proc/$p/cmdline | grep -q 'utilization.gpu --format=csv,noheader,nounits -l 5' && kill "$p"
done
sleep 2
[ -d "$W/results/$1" ] && mv "$W/results/$1" "$W/results/${1}_aborted_$(date +%H%M%S)"
cd "$W" && setsid nohup bash chain118j.sh "$@" > /dev/null 2>&1 < /dev/null &
