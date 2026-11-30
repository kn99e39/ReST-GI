#!/usr/bin/env bash
# Run one WL112 python command in the WL111A frozen-stack container (lab70/ctr_r111a.sh of WL111A; GPU by WL111A_GPU, no
# CPU cap). usage: run_r112.sh NAME SCRIPT.py ARGS...
set -eu
name=$1; shift
R=$HOME/rest_sss101a
py=$HOME/NeuralShaderDemo/external/8dna26/.venv/bin/python
cd "$R/experiments/ecro_rep112"
exec "$R/experiments/ecro_recon111a/lab70/ctr_r111a.sh" "rep112_$name" env REP112_OUT="${REP112_OUT:-$R/results/ecro_rep112}" \
  RECON111A_OUT="$R/results/ecro_recon111a" REP112_ITERS="${REP112_ITERS:-20000}" \
  REP112_WORKER="${REP112_WORKER:-single}" REP112_METRIC_THREADS="${REP112_METRIC_THREADS:-1}" "$py" "$@"
