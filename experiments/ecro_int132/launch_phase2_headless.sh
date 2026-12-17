#!/usr/bin/env bash
# Runs the committed chain132_phase2.sh unchanged with a valid stdin. Under the headless Task Scheduler launcher
# (launch132_task.ps1, conhost --headless) bash has no usable stdin and the copy-back check `sha256sum -c` dies with
# "failed to set file descriptor text/binary mode: Bad file descriptor" (seen in restore63_wl132.sh, 2026-12-15).
cd C:/Projects/ReST-GI || exit 2
exec bash experiments/ecro_int132/chain132_phase2.sh < /dev/null
