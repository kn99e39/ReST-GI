"""Order 3 of the camera image read from one set of light-traced second-order deposits at several patch sizes, with one
number per patch (flux / area, no in-patch lattice, no directions), against the path-traced order 3 (diagnostic): does the
light missing from the states come back when hidden and seen surfaces no longer share a patch?

    python near_surface_check.py PROTOCOL PATHS.npz [PATHS.npz ...] [--arms grid:.2 grid:.05 atlas:.2 atlas:.2:.02] [--launches 16] [--spp 16]

arms: partition:patch size, for the atlas also :min_fraction (support, in patch areas, below which separate pieces are packed).

A direction-free density is exact for x2 on diffuse parts; for x2 on the medium or the glass it is an approximation, so
the shares by x2 are printed apart. "reached": share of the diffuse parts' area in patches that got any deposit of any order up to --reach.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import lego_run as R
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--arms", nargs="+", default=["grid:.2", "grid:.1", "grid:.05", "grid:.025"])
    ap.add_argument("--launches", type=int, default=16)
    ap.add_argument("--packets", type=int, default=1 << 20)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--reach", type=int, default=6)
    ap.add_argument("--build-only", action="store_true", help="build and keep the carriers of the arms, then stop")
    ap.add_argument("--torch-gb", type=float, default=0., help="cap of torch's memory when other jobs share the card")
    a = ap.parse_args()
    if a.torch_gb:
        torch.cuda.set_per_process_memory_fraction(a.torch_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    L = R.Lego(P)
    from coflo.geometry.atlas import AtlasOptions
    from coflo.physical.interop import index_torch, release_device_memory, to_torch3, to_torch_rgb
    from coflo.physical.tracing import trace_light
    from coflo.rendering.transport_camera import TransportCamera
    ad, DT = L.adapter, torch.float64
    cars = {}
    for size in a.arms:
        t = time.time()
        kind, edge, *rest = size.split(":")
        how = dict(partition=kind, frame=None, atlas=AtlasOptions(min_fraction=float(rest[0])) if rest else None)
        cars[size] = R.carrier([replace(x, patch_size=float(edge), **how) for x in L.adapter.specs])
        print(f"arm {size}: {cars[size].NP} patches, {time.time() - t:.0f} s, torch {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    if a.build_only:
        sys.stdout.flush()
        os._exit(0)
    second = {s: [torch.zeros(c.NP, 3, dtype=DT, device="cuda") for _ in range(2)] for s, c in cars.items()}
    seen = {s: torch.zeros(c.NP, dtype=torch.bool, device="cuda") for s, c in cars.items()}
    half = 0

    def on_dep(order, dep):
        surface = index_torch(dep.surface)
        if not len(surface):
            return
        point, w, flux = to_torch3(dep.point), to_torch3(dep.packets.direction), to_torch_rgb(dep.packets.flux)
        prim = index_torch(dep.prim) if getattr(dep, "prim", None) is not None else None
        for s, c in cars.items():
            patch = c.address(surface, point, w, prim)[0]
            seen[s][patch] = True
            if order == 2:
                second[s][half].index_add_(0, patch, flux.to(DT))

    t = time.time()
    for k in range(a.launches):
        half = k % 2
        trace_light(ad, a.packets, a.reach, 424200 + k, None, on_dep)
        release_device_memory()
    print(f"deposits: {time.time() - t:.0f} s", flush=True)
    cam = TransportCamera(ad, L.car, a.spp, 78, medium_excursion=True, connect=True)
    _, rec = cam.trace()
    release_device_memory()
    ray, _ = ad.rays(5, 1)
    part = np.array(ad.shape_index(ad.scene.ray_intersect(ray))).astype(int)
    z = [np.load(p) for p in a.paths]
    share = np.array([float(x["spp"]) for x in z]) / sum(float(x["spp"]) for x in z)
    want = sum(k * x["orders"][3].astype(float) for k, x in zip(share, z))
    names = [s.shape_id for s in ad.specs]
    optical = torch.tensor([n in L.optical for n in names], device="cuda")
    regions = [("image", part < len(names))] + [(n, part == k) for k, n in enumerate(names) if (part == k).sum() > 300]
    for s, c in cars.items():
        dens = [f / (a.launches // 2) / (c.patch_area[:, None] * math.pi) for f in second[s]]
        got = np.zeros((2, 2, cam.pixels, 3))                       # x2 on diffuse / optical parts, halves
        for lo in range(0, len(rec["surface"]), 1 << 20):
            sl = slice(lo, lo + (1 << 20))
            surf = rec["surface"][sl]
            patch = c.address(surf, rec["point"][sl], rec["direction"][sl], None if rec.get("prim") is None else rec["prim"][sl])[0]
            for h in range(2):
                v = dens[h][patch] * rec["weight"][sl]
                for o in range(2):
                    m = optical[surf] == bool(o)
                    buf = torch.zeros(cam.pixels, 3, dtype=DT, device="cuda")
                    buf.index_add_(0, rec["pixel"][sl][m], v[m])
                    got[o, h] += buf.cpu().numpy() / a.spp
        plain = ~optical[c.patch_surface]
        reached = float((c.patch_area * (seen[s] & plain)).sum() / (c.patch_area * plain).sum())
        print(f"arm {s}: {c.NP} patches, reached {reached:.3f} of the diffuse area", flush=True)
        for n, m in regions:
            ref = want[m].sum(0)
            print(f"  {n:12s} / paths {[(got[:, h][:, m].sum((0, 1)) / ref).round(3).tolist() for h in range(2)]}  part with x2 on diffuse "
                  f"{(got[0].mean(0)[m].sum(0) / ref).round(3).tolist()}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
