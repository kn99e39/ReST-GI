"""Separate fresh-process JIT/load and warm exterior evidence on authentic rays."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import torch

from scope135b import CA, C, Resident, W, clock, frame, settings
from continuation import recorded_walk
from device_schedule import program as scheduler
from replay import device_program as replay


def run(out):
    resident = Resident("B_SPH", ["V0"])
    cfg = settings(resident, "V0", "uniform_1")
    captured = []
    original = CA.continuation

    def record(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs):
        captured.append((ctx.scene, ctx.obj, (o + 1e-4*d).float().cpu().numpy(), d.float().cpu().numpy(), seed))
        return original(scene, ctx, pl, o, d, arms, generator, seed, *args, **kwargs)

    with patch.object(CA, "continuation", record):
        frame(resident, "S", "V0", cfg, False)
    args = captured[0]
    dr = W.dr
    inventory = []
    if hasattr(dr.JitFlag, "KernelHistory"):
        dr.kernel_history_clear()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
            _, first = clock(lambda: recorded_walk(*args))
        inventory = [{k: v for k, v in e.items() if isinstance(v, (int, float, bool))} for e in dr.kernel_history()]
    else:
        _, first = clock(lambda: recorded_walk(*args))
    warm = [clock(lambda: recorded_walk(*args))[1] for _ in range(4)]
    dev = resident.model.dom.sigma_a.device
    C.jdump({"rays": len(args[2]), "jit_inventory": inventory, "first_recorded": first, "warm_recorded": warm,
             "retained_nvrtc_module_ms": {"scheduler": scheduler(dev)[0][3], "replay": replay(dev)[0][3]},
             "scope": "Fresh process, existing disk cache preserved. First recorded exterior completion includes JIT/cache lookup, staging and execution."}, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.no_grad():
        run(a.out)
    C.flush_profiler()
    os._exit(0)
