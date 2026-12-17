#!/usr/bin/env bash
# copy the code this run needs to LabServer69 (run from the repository root on the PC)
set -e
ssh LabServer69 'mkdir -p ~/rest_glass132a/repo/experiments ~/rest_glass132a/logs'
tar cf - --exclude=__pycache__ --exclude='*.png' experiments/ecro_rt117/*.py experiments/ecro_lr3_114a/*.py experiments/ecro86/*.py experiments/ecro86/protocol experiments/ecro86/data experiments/ecro_lr3_102/*.py experiments/ecro_lr3_114c/*.py experiments/ecro_bmw118b/*.py experiments/ecro_int132/*.py experiments/ecro_int132/IFACE132.md experiments/ecro_glass132a | ssh LabServer69 'tar xf - -C ~/rest_glass132a/repo && find ~/rest_glass132a/repo -name "*.sh" -o -name "*.py" | xargs sed -i "s/\r$//"'
