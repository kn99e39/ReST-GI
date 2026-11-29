#!/usr/bin/env bash
# Wait until the chain whose state file is $1 reports COMPLETE (exit 1 on FAILED), then exec chain_r112.sh with the rest.
O=$HOME/rest_sss101a/results/ecro_rep112
until grep -qE '^[^ ]+ (COMPLETE|FAILED)' "$O/$1.state" 2>/dev/null; do sleep 30; done
grep -q ' FAILED' "$O/$1.state" && exit 1
shift
exec bash "$HOME/rest_sss101a/experiments/ecro_rep112/lab70/chain_r112.sh" "$@"
