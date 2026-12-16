"""Determine whether the pre-__dlpack__ Dr.Jit release exposes CUDA Torch export."""

import argparse
import os
from pathlib import Path

import torch

from measure_camera import C, O, W


def main(out):
    tensor = torch.arange(8192, device=O.DEV, dtype=torch.float32)
    torch.cuda.current_stream().synchronize()
    original = W.F(tensor)
    generated = original * 3 - 2
    W.dr.eval(generated)
    W.dr.sync_thread()
    methods = [key for key in dir(generated) if any(word in key.lower() for word in ("torch", "dlpack", "data", "cuda", "index", "entry"))]
    report = {"float_methods": methods, "tensor_methods": [key for key in dir(W.mi.TensorXf) if "torch" in key], "routes": {}}
    paths = {"array_torch": lambda x: x.torch(), "capsule": lambda x: torch.from_dlpack(x.__dlpack__()),
             "tensor_torch": lambda x: W.mi.TensorXf(x, shape=(len(x),)).torch()}
    for key, fn in paths.items():
        try:
            echo, target = fn(original), fn(generated)
            labels = fn(W.I32(1) + W.dr.arange(W.I32, len(tensor)))
            report["routes"][key] = {"device": str(target.device), "source_alias": echo.data_ptr() == tensor.data_ptr(),
                                     "exact": torch.equal(target, tensor * 3 - 2),
                                     "int32_device": str(labels.device), "int32_exact": bool((labels == tensor + 1).all())}
        except (TypeError, RuntimeError, AttributeError) as e:
            report["routes"][key] = {"error": str(e)}
    C.jdump(report, out)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
    C.flush_profiler()
    os._exit(0)
