"""Where the light of one medium excursion goes on the Lego scene (diagnostic, no result): per channel the share that
leaves, is absorbed, is still inside after max_collisions, and is lost at the boundary (no exit found, or met from outside).

    python walk_loss.py PROTOCOL [--walks 4194304]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import lego_run as R
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--walks", type=int, default=1 << 22)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    L = R.Lego(P)
    import drjit as dr
    import mitsuba as mi
    from coflo.physical.interop import release_device_memory, rng, to_torch_rgb
    from coflo.physical.tracing import medium_walk
    m = L.adapter.medium
    real, cap = m["albedo"], m["max_collisions"]

    def entries(seed):                              # camera rays on the medium, as the camera's excursions start
        ray, _ = L.adapter.rays(seed, max(1, a.walks // P["resolution"] ** 2))
        si = L.adapter.scene.ray_intersect(ray)
        return si.p, ray.d, si.is_valid() & dr.eq(L.adapter.shape_index(si), L.spec(m["shape_id"]))

    for name, albedo, collisions in (("scene albedo", real, cap), ("albedo 1", [1.] * 3, cap), ("albedo 1, 8x collisions", [1.] * 3, 8 * cap)):
        m["albedo"], m["max_collisions"] = albedo, collisions
        p, d, on = entries(5)
        dr.eval(p, d, on)
        n = float(np.array(on).sum())
        led = {}
        _, _, b, _ = medium_walk(L.adapter, p, d, rng(dr.width(p), 9), on, led)
        out = to_torch_rgb(b).double().sum(0) / n
        rows = {k: [round(x, 5) for x in v]
                for k, v in led.items() if k in ("truncated", "lost")}
        print(f"{name:26s} collisions {collisions}  entries {int(n)}  leaves {[round(x, 5) for x in out.tolist()]}  {rows}", flush=True)
        release_device_memory()
    m["albedo"], m["max_collisions"] = real, cap
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
