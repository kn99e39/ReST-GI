#!/usr/bin/env bash
# WL116B machine handover (execution only; owner request 2026-11-30: run on the RTX 5080 tonight, then move the chain to the lab GPU the
# owner designates). Nothing here changes estimator semantics: constructions are bit-identical across RTX 5080 / 3090 (WL116 check),
# extensions resume per piece (stageA116b *.partial), every chain step is resumable through its marker, Stage D reads the serialized
# initialisations (results/ecro_sa116b/primary/stageD/init).
#
#   bash handover.sh status                      GPU / disk / process overview of the local PC, LabServer69 and vislab70
#   bash handover.sh presync  HOST               copy code + read-only inputs + every COMPLETED WL116B file to HOST (incremental; the
#                                                local chain keeps running)
#   bash handover.sh go       HOST GPU           presync, stop the local chain, final sync (incl. partial pieces / readout parts),
#                                                launch the chain on HOST with CUDA_VISIBLE_DEVICES=GPU
#   bash handover.sh worker   HOST GPU CMD ...   mixed mode: one construction command on HOST while the local chain continues, e.g.
#                                                worker 69 0 extend 2048 F1 F2   |   worker 69 0 conC 2048 N9 N10
#   bash handover.sh pull     HOST               mixed mode: copy constructions COMPLETED on HOST back (the local chain skips DONE geometries)
# HOST: 69 / LabServer69, or 70 / vislab70 (nd@100.115.109.101; /home ~34 GB free: too little for a full move).
set -u
REPO=/c/Projects/ReST-GI; RES=results/ecro_sa116b/primary; B='~/rest_sa116b'
RPY='~/NeuralShaderDemo/external/8dna26/.venv/bin/python'
LOG=$REPO/results/ecro_sa116b/handover.log
TMPL=$REPO/results/ecro_sa116b/.handover_list
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
host() { case "$1" in vislab70|70) echo nd@100.115.109.101;; 69|LabServer69) echo LabServer69;; *) echo "$1";; esac; }
SSH() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=60 "$@"; }
cd "$REPO" || exit 1

status() {
  echo "== local $(date '+%F %T')"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  tail -2 "$RES/status.txt" 2>/dev/null
  for h in LabServer69 nd@100.115.109.101; do
    echo "== $h"
    SSH "$h" "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader;
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read p m; do
        echo \"  pid\$p\$m \$(ps -o etime=,args= -p \$p | cut -c1-110)\"; done; df -h ~ | tail -1" 2>&1
  done
}

stage_inputs() {     # code + read-only inputs (the LabServer69 WL116A staging ~/rest_sa116a is reused: renamed to ~/rest_sa116b)
  local H=$1
  SSH "$H" "test -d $B || { test -d ~/rest_sa116a && mv ~/rest_sa116a $B; }; mkdir -p $B/repo" || return 1
  git -c core.autocrlf=false archive HEAD | SSH "$H" "tar -xf - -C $B/repo && echo $(git rev-parse HEAD) > $B/repo/COMMIT" || return 1
  say "code $(git rev-parse --short HEAD) -> $H"
  for d in results/ecro_material100 results/ecro_fd114/design results/ecro_sa116/dev/tests results/ecro_sa116/primary/stageD \
           results/ecro_sa116/primary/local_stageA_conJ_digest.json results/ecro_sss113/probe results/ecro_sss113/dev \
           results/ecro_sa116/vislab70 results/ecro_sa116/primary/stageA/capture results/ecro_sa116/primary/stageA/conJ \
           results/ecro_sr115/primary results/ecro_sss113/primary results/ecro_fd114/primary \
           results/ecro_sa116a/primary/analysis results/ecro_sa116a/primary/stageA/conJ_n1024; do
    m=".staged_$(echo "$d" | tr '/.' '__')"
    SSH "$H" "test -e $B/$m" && continue
    t0=$(date +%s)
    tar -cf - "$d" | SSH "$H" "tar -xf - -C $B/repo && touch $B/$m" || { say "FAILED input $d"; return 1; }
    say "input $d $(du -sh "$d" | cut -f1) in $(( $(date +%s) - t0 )) s -> $H"
  done
}

LINKTREES="$RES/stageA/conJ $RES/stageA/streams $RES/stageA/capture $RES/stageC/conJ $RES/stageC/streams $RES/stage0/check"
big_files() {        # completed large files (> 20 MB): construction files only once their directory has DONE; others written atomically
  local age=$1
  find "$RES" -type f -size +20M $age ! -name "*.tmp*" ! -path "*.partial/*" ! -name "part_*" 2>/dev/null | while read -r f; do
    for t in $LINKTREES; do case "$f" in "$t"/*) continue 2;; esac; done
    case "$f" in */conJ_n*/*|*/probeJ/*) [ -e "$(dirname "$f")/DONE" ] || continue;; esac
    echo "$f"
  done
}

sync_results() {
  local H=$1 final=${2:-0} age="-mmin +2"
  [ "$final" = 1 ] && age=""
  SSH "$H" "mkdir -p $B/repo && touch $B/.synced_list && cat $B/.synced_list" > "$TMPL.remote" || return 1
  big_files "$age" | sort > "$TMPL.local"
  comm -23 "$TMPL.local" <(sort "$TMPL.remote") > "$TMPL.todo"
  if [ -s "$TMPL.todo" ]; then
    t0=$(date +%s)
    tar -cf - -T "$TMPL.todo" | SSH "$H" "tar -xf - -C $B/repo" || { say "FAILED big files"; return 1; }
    SSH "$H" "cat >> $B/.synced_list" < "$TMPL.todo"
    say "synced $(wc -l < "$TMPL.todo") large files ($(cat "$TMPL.todo" | xargs du -cb 2>/dev/null | tail -1 | cut -f1) B) in $(( $(date +%s) - t0 )) s -> $H"
  fi
  local ex=(--exclude="*.tmp*")
  for t in $LINKTREES; do ex+=(--exclude="$t"); done
  [ "$final" = 1 ] || ex+=(--exclude="*.partial" --exclude="part_*")
  find "$RES" -type f ! -size +20M > "$TMPL.small"
  [ "$final" = 1 ] && find "$RES" -type f \( -path "*.partial/*" -o -name "part_*" \) ! -name "*.tmp*" >> "$TMPL.small"
  grep -v -F -f <(printf '%s/\n' $LINKTREES) "$TMPL.small" | grep -v "\.tmp" | { [ "$final" = 1 ] && cat || grep -v -E "\.partial/|/part_"; } | sort -u > "$TMPL.small2"
  tar -cf - -T "$TMPL.small2" | SSH "$H" "tar -xf - -C $B/repo" || { say "FAILED small files"; return 1; }
  if [ "$final" = 1 ]; then
    SSH "$H" "cd $B/repo/$RES && rm -f logs/finalizeA.done logs/finalizeC.done analysis/levels.json analysis/levelsC.json"
  fi
  say "results synced -> $H (final=$final, $(wc -l < "$TMPL.small2") small files)"
}

stop_local() {
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { (\$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'chain1?16b?\.sh|chain[BCDE]116\.sh') -or (\$_.Name -eq 'python.exe' -and \$_.CommandLine -match 'experiments[/\\\\]ecro_sa116[/\\\\]') } | ForEach-Object { 'stop ' + \$_.ProcessId + ' ' + \$_.Name; Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
  echo "$(date '+%F %T') HANDOVER local chain stopped (owner request; resumable)" >> "$RES/status.txt"
}

launch() {
  local H=$1 G=$2
  SSH "$H" "cd $B/repo && echo \"\$(date '+%F %T') HANDOVER resumed on \$(hostname) GPU $G commit=\$(cat COMMIT)\" >> $RES/status.txt &&
    (WL116_PY=$RPY CUDA_VISIBLE_DEVICES=$G setsid nohup bash experiments/ecro_sa116/chain116b.sh $RES > $RES/chain_remote.out 2>&1 < /dev/null &) ; sleep 30; tail -3 $RES/status.txt"
}

case "${1:-}" in
  status)  status ;;
  presync) H=$(host "$2"); stage_inputs "$H" && sync_results "$H" 0 ;;
  go)      H=$(host "$2"); G=$3; stage_inputs "$H" || exit 1; sync_results "$H" 0 || exit 1
           touch "$REPO/results/ecro_sa116b/WATCHDOG_OFF"; sleep 2; stop_local; sleep 5   # watchdog116b.sh must not relaunch locally
           sync_results "$H" 1 || exit 1; launch "$H" "$G"; say "HANDOVER done -> $H GPU $G" ;;
  worker)  H=$(host "$2"); G=$3; shift 3; cmd=$1; shift
           case "$cmd" in extend|extendC) S=stageA116b.py;; conC|probesB) S=stageC116b.py;; *) echo "unknown $cmd"; exit 1;; esac
           SSH "$H" "cd $B/repo && (WL116_CHUNK=2 WL116_CONB=16 PYTHONUTF8=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$G setsid nohup $RPY -B experiments/ecro_sa116/$S $cmd $RES $* > $RES/logs/worker_\$(date +%m%d_%H%M).log 2>&1 < /dev/null &)"
           say "worker on $H GPU $G: $S $cmd $*" ;;
  pull)    H=$(host "$2")
           for c in $(SSH "$H" "cd $B/repo && find $RES/stageA $RES/stageC -mindepth 2 -maxdepth 2 -type d 2>/dev/null | grep -E '/conJ_n[0-9]+/'"); do
             [ -e "$c/DONE" ] && continue
             SSH "$H" "test -e $B/repo/$c/DONE" || continue
             SSH "$H" "cd $B/repo && tar -cf - $c" | tar -xf - && say "pulled $c from $H"
           done ;;
  *) sed -n 2,19p "$0" ;;
esac
