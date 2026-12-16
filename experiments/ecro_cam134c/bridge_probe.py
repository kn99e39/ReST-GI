"""Qualify available CUDA tensor exchange on the installed Dr.Jit runtime."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from measure_camera import C, O, W


def run(out):
    report = {"torch": torch.__version__, "drjit": getattr(W.dr, "__version__", "unknown"),
              "mitsuba": getattr(W.mi, "__version__", "unknown"), "cases": []}
    for n in (1, 4096):
        a = torch.arange(n, device=O.DEV, dtype=torch.float32) * 0.125 - 11
        torch.cuda.current_stream().synchronize()
        val = W.F(a)
        y = val * 3 + 7
        W.dr.eval(y)
        W.dr.sync_thread()
        col = torch.from_dlpack(y)
        echo = torch.from_dlpack(val)
        row = {"rows": n, "cuda_source_alias": a.data_ptr() == echo.data_ptr(),
               "cuda_result": col.is_cuda, "dtype": str(col.dtype),
               "exact": torch.equal(col, a * 3 + 7), "source_preserved": torch.equal(echo, a)}
        if not all(row[k] for k in ("cuda_result", "exact", "source_preserved")):
            raise ValueError(row)
        torch.cuda.current_stream().synchronize()
        report["cases"].append(row)
    C.jdump(report, out)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        run(a.output)
    except (TypeError, RuntimeError, AttributeError) as error:
        C.jdump({"available": False, "error": str(error)}, a.output)
        print(type(error).__name__, error, flush=True)
    C.flush_profiler()
    os._exit(0)
