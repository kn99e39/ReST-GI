"""Replay unaffected and affected original concentrated-light witnesses."""

import argparse
import os
from pathlib import Path

import torch

from measure import C, execution
import held_camera


def route(arm):
    return execution("BD" if arm == "O_CAM0" else arm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("witness", choices=("S128", "L132"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    held_camera.route = route
    with torch.no_grad():
        held_camera.witnesses(a.out, "G", a.witness)
    C.flush_profiler()
    os._exit(0)
