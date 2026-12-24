"""Order 3 of the camera image read from light-traced states of several patch sizes, against the path-traced order 3 of
path_orders.py (diagnostic): how much light does the state's resolution move away from what the camera sees?

    python resolution_check.py PROTOCOL PATHS.npz [PATHS.npz ...] [--sizes .8 .4 .2 .15] [--launches 16]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import lego_run as R
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--sizes", type=float, nargs="+", default=[.8, .4, .2, .15])
    ap.add_argument("--launches", type=int, default=16)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    z = [np.load(p) for p in a.paths]
    w = np.array([float(x["spp"]) for x in z]) / sum(float(x["spp"]) for x in z)
    want = sum(k * x["orders"][3].astype(float) for k, x in zip(w, z))
    se2 = sum(k * k * x["var"][3].astype(float) for k, x in zip(w, z))
    for size in a.sizes:
        L = R.Lego(dict(P, patch_size=size))
        from coflo.physical.interop import release_device_memory      # after Lego() has chosen the Mitsuba variant
        from coflo.rendering.transport_camera import TransportCamera
        from coflo.training.targets import probe_states
        from coflo.transport.field import FunctionalField
        ad, car, t = L.adapter, L.car, time.time()
        ray, _ = ad.rays(5, 1)
        part = np.array(ad.shape_index(ad.scene.ray_intersect(ray))).astype(int)
        cam = TransportCamera(ad, car, P["camera_spp_per_half"], 77, medium_excursion=True, connect=True)
        _, rec = cam.trace()
        got = []
        for half in range(2):
            f = {"Y2": FunctionalField(car, 5, 11)}
            probe_states(ad, car, f, 4, P["packets"], a.launches // 2, 900 + 50000 * half)
            got.append(cam.read(rec, f["Y2"]).cpu().numpy())
            del f
            release_device_memory()
        print(f"patch size {size}: {car.NP} patches, {time.time() - t:.0f} s", flush=True)
        names = [s.shape_id for s in ad.specs]
        for name, mask in [("image", part < len(names))] + [(n, part == k) for k, n in enumerate(names) if (part == k).sum() > 300]:
            ref, se = want[mask].sum(0), np.sqrt(se2[mask].sum(0))
            print(f"  {name:12s} state / paths {[(x[mask].sum(0) / ref).round(3).tolist() for x in got]}  paths {ref.round(1).tolist()} relative se {(se / ref).round(3).tolist()}", flush=True)
        del rec, cam, L, ad, car
        release_device_memory()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
