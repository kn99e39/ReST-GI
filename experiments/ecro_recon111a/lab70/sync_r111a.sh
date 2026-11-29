#!/usr/bin/env bash
# Sync WL111A code (experiments/ecro_recon111a), the unchanged WL111 code it imports (experiments/ecro_recon111) and the
# unchanged WL110 harness (experiments/bench111; owner-requested WL110 H1/H2 correction, 2026-11-30) to LabServer70; WL112 adds experiments/ecro_rep112. No other experiment directory on the host is touched.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude=__pycache__ -cf - experiments/ecro_recon111a experiments/ecro_recon111 experiments/bench111 experiments/ecro_rep112 \
  | ssh LabServer70 'mkdir -p ~/rest_sss101a && tar -xmf - -C ~/rest_sss101a && chmod +x ~/rest_sss101a/experiments/ecro_recon111*/lab70/*.sh ~/rest_sss101a/experiments/ecro_rep112/lab70/*.sh' 2>&1 | grep -v manpath || true
echo synced
