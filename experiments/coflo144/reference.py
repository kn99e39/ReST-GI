"""Path-traced reference of the Lego scene: Mitsuba volpathmis on the adapter's camera rays (box pixel filter), without
a depth limit. Nothing of the CoFLO transport is used. Mitsuba counts every collision in a medium as a path vertex, so
this reference is the total image; orders of the package's event counting cannot be separated in it. The scene is rendered
100 times as large: at its own size Mitsuba's ray offset jumps over the thin yellow layer above opaque parts (lego_scene.build).

    python reference.py OUT.npz --resolution 256 --spp 256 --seed 1 [--seconds 90]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=.05)
    ap.add_argument("--enlarge", type=float, default=100., help="1: as the references before 2026-12-26 07:40")
    ap.add_argument("--seconds", type=float, default=float("inf"))
    a = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    if hasattr(dr.JitFlag, "AtomicReduceLocal"):
        dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                # wrong float32 sums on the RTX 5080 (worklog 144, 4.9)
    import lego_scene
    from coflo.physical.mesh_scene import MeshSceneAdapter
    scene, _, _ = lego_scene.build(mi, a.scale, a.resolution, enlarge=a.enlarge)
    rays = MeshSceneAdapter(scene, 1.).rays
    n, t = a.resolution ** 2, time.time()
    integrator = mi.load_dict({"type": "volpathmis", "max_depth": -1, "rr_depth": 64})
    total, square, done = np.zeros((n, 3)), np.zeros((n, 3)), 0
    while done < a.spp and time.time() - t < a.seconds:
        ray, pixel = rays(a.seed * 7919 + done, a.batch)
        sampler = mi.load_dict({"type": "independent"})
        sampler.seed((a.seed * 104729 + done + 1) & 0xffffffff, n * a.batch)
        v = integrator.sample(scene, sampler, mi.RayDifferential3f(ray))[0]
        v = np.nan_to_num(np.stack([np.array(v[c], np.float64) for c in range(3)], -1), posinf=0., neginf=0.)
        batch = v.reshape(n, a.batch, 3).mean(1)
        total += batch * a.batch
        square += batch ** 2 * a.batch
        done += a.batch
    mean = total / done
    var = np.maximum(square / done - mean ** 2, 0) / max(done // a.batch - 1, 1)
    np.savez_compressed(a.out, R=mean.astype(np.float32), var=var.astype(np.float32), spp=done, enlarge=a.enlarge, seconds=time.time() - t)
    print(f"{done} spp, {time.time() - t:.1f} s, mean {mean.mean(0)}, relative noise {np.sqrt(var.sum(0)) / total.sum(0) * done}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
