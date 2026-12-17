"""Prove independence of the original domain-first native validation buffer."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from measure import C, W, Resident, SEED, clock
from measure_camera import O
from candidate import replacement


def run(out):
    diagnostic = " + [(v[c], (pix * 5 + 4) * 3 + c, ao) for c in range(3)]"
    consumed_only = replacement(W.render_n_split, ((diagnostic, ""),))
    resident = Resident("B_SPH", ["V0"])
    context = resident.context["V0"][0]
    chunk = O.R.chunk_for(context.res, O.R.N_CHUNK)
    report = {"revision": C.git_head(), "rows": {}, "scope": "Separate estimator-dependency probe. Scored frames retain both native outputs."}
    for spp in (1, 4, 64):
        left, old = clock(lambda: W.render_n_split(context, spp, SEED, chunk=chunk))
        right, new = clock(lambda: consumed_only(context, spp, SEED, chunk=chunk))
        report["rows"][str(spp)] = {"consumed_bitwise": bool(np.array_equal(left[0], right[0])),
                                     "original_diagnostic_nonzero": bool(left[1].any()),
                                     "removed_diagnostic_zero": not bool(right[1].any()),
                                     "original_ms": old["wall_ms"], "isolated_probe_ms": new["wall_ms"]}
    C.jdump(report, out)
    print(report["rows"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.no_grad():
        run(a.out)
    C.flush_profiler()
    os._exit(0)
