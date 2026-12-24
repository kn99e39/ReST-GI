"""Memory and time of every stage of the first bounces of a Lego state build (diagnostic, no result).

    python state_diag.py PROTOCOL [--arm learned|physical] [--bounces 2]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import lego_run as R
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--arm", default="learned")
    ap.add_argument("--bounces", type=int, default=2)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    L = R.Lego(P)
    from coflo.physical.interop import release_device_memory
    from coflo.transport.compose import _couple, _source
    from coflo.transport.operator import SpatialWeights, apply_response
    last = time.time()

    def mark(name):
        nonlocal last
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        g = 2 ** 30
        now, torch_now, reserved, peak = (total - free) / g, torch.cuda.memory_allocated() / g, torch.cuda.memory_reserved() / g, torch.cuda.max_memory_allocated() / g
        seconds = time.time() - last
        release_device_memory()
        free, _ = torch.cuda.mem_get_info()
        print(f"{name:28s} {seconds:7.1f} s  torch {torch_now:5.2f} peak {peak:5.2f} reserved {reserved:5.2f}  device {now:5.2f}  other {now - reserved:5.2f}  after release {(total - free) / g:5.2f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()
        last = time.time()

    mark("scene")
    ops, spatial = L.operators(), SpatialWeights(L.car, 7, 5, L.group_scale, per_node=P["spatial_per_node"], seed=3)
    doms = L.domains(a.arm, R.DATA / P["out"])
    mark("operators, domains")
    e = _source(L.adapter, L.car, P["packets"], P["launches"], 5, doms)
    mark("source")
    for k in range(a.bounces):
        b = apply_response(e, ops, spatial)
        mark(f"bounce {k}: surfaces")
        for i, dom in enumerate(doms):
            dom(e, b, adapter=L.adapter, launches=P["launches"], packets=P["packets"], seed=100 * k + i)
            mark(f"bounce {k}: {type(dom).__name__} {i}")
        for s, rows in getattr(getattr(b, "exits", None), "rows", {}).items():
            print("   exit rays of", s, sum(len(r[0]) for r in rows))
        del e
        e = _couple(L.adapter, L.car, b, P["launches"], P["packets"], 1000 + k, doms)
        mark(f"bounce {k}: coupling")
        del b
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
