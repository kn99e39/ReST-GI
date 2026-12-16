"""Exact device address checks for invalid faces, bin edges and strided input."""

import argparse
import os
from pathlib import Path

import torch

from measure_camera import C, CA, O, clock
from receiver_compile import compiled_address, load_receiver, layout


def run(output):
    count = len(CA.S.FACE_NB)
    cell = CA.S.HB_R
    device = torch.device(O.DEV)
    torch.zeros(1, device=device)
    val = torch.arange(-1, max(max(pair) for pair in CA.S.FACE_NB) + 2, device=device, dtype=torch.float64) * cell
    val = torch.cat((val, val.nextafter(torch.full_like(val, float("inf"))),
                     val.nextafter(torch.full_like(val, -float("inf"))),
                     torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0], device=device)))
    f = torch.arange(-1, count + 1, device=device).repeat_interleave(val.numel())
    u = val.repeat(count + 2)
    v = torch.full_like(u, cell * 0.5)
    cold, elapsed = clock(lambda: load_receiver(device))
    tested = {}
    for label, args in [("u_bins", (f, u, v)), ("v_bins", (f, v, u)), ("strided", (f[::2], u[::2], v[::2])),
                        ("empty", (f[:0], u[:0], v[:0]))]:
        want, got = CA.S.bin_index(*args), compiled_address(*args)
        bad = (want != got).nonzero().flatten()
        tested[label] = {"rows": len(want), "mismatches": len(bad), "examples": [
            [int(args[0][i]), str(float(args[1][i])), str(float(args[2][i])), int(want[i]), int(got[i])]
            for i in bad[:16].tolist()]}
    C.jdump({"cold": elapsed, "compile_load_ms": cold[3], "cases": tested, "retained_bytes": count * 3 * 8,
             "cache": str(layout.cache_info())}, output)
    print(tested, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
    C.flush_profiler()
    os._exit(0)
