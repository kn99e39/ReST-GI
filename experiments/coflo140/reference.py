"""Independent path-traced reference R0 of a mesh scene, by transport order (WL140).

Mitsuba's own ``path`` integrator (next-event estimation with multiple importance sampling, no Russian roulette below
the declared depth) is evaluated on the adapter's camera rays (box pixel filter: uniform inside each pixel), once
per maximum depth with the same sampler seed. With equal seeds the paths of two depths share their prefix, so the
difference of consecutive depths is each sample's contribution of exactly that many scattering events:

  EMIT = I(1)            emitters seen directly
  n1   = I(2) - I(1)     one scattering event (direct light)
  n2   = I(3) - I(2)
  n3p  = I(D + 1) - I(3) three to D events

Nothing of the CoFLO transport is used; the scene is unchanged.

    python reference.py <scene> --depth 16 --spp 1024 --seed 1401000 --out DIR
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def render_bands(mi, dr, adapter, depth, spp, seed, batch):
    """[4, pixels, 3] float64 sample means: EMIT, n1, n2, n3p."""
    width, height = adapter.resolution
    pixels = width * height
    depths = (1, 2, 3, depth + 1)
    acc = np.zeros((len(depths), pixels, 3), np.float64)
    done = 0
    while done < spp:
        b = min(batch, spp - done)
        ray, pixel = adapter.rays(seed * 7919 + done, b)
        pix = np.array(pixel).astype(np.int64)
        for k, md in enumerate(depths):
            integrator = mi.load_dict(dict(type="path", max_depth=md, rr_depth=depth + 100))
            sampler = mi.load_dict(dict(type="independent"))
            sampler.seed((seed * 104729 + done + 1) & 0xffffffff, pixels * b)
            value, _, _ = integrator.sample(adapter.scene, sampler, mi.RayDifferential3f(ray), None, mi.Bool(True))
            rgb = np.stack([np.asarray(value[c], np.float64) for c in range(3)], -1)
            rgb[~np.isfinite(rgb).all(-1)] = 0.
            np.add.at(acc[k], pix, rgb)
            del integrator, sampler, value
        done += b
    acc /= spp
    return np.stack((acc[0], acc[1] - acc[0], acc[2] - acc[1], acc[3] - acc[2]))


def pixel_rois(mi, dr, adapter, seed=5, spp=16):
    """surface: every jittered ray of the pixel first hits the front side of a carrier surface that is not an emitter."""
    from coflo.physical.tracing import facing
    width, height = adapter.resolution
    ray, pixel = adapter.rays(seed, spp)
    si = adapter.scene.ray_intersect(ray)
    index = adapter.shape_index(si)
    facing(adapter, si, index, ray.d)
    ok = si.is_valid() & (index < len(adapter.specs)) & (si.wi.z > 1e-6) & dr.eq(si.emitter(adapter.scene, si.is_valid()), None)
    surface = np.ones(width * height, bool)
    np.logical_and.at(surface, np.array(pixel).astype(np.int64), np.array(ok))
    return surface.reshape(height, width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1401000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch-size", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scenes
    from coflo.physical.mesh_scene import MeshSceneAdapter
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = scenes.load(a.scene, mi)
    adapter = MeshSceneAdapter(scene, a.patch_size)
    width, height = adapter.resolution
    halves, seconds = [], []
    for h in range(2):
        t = time.time()
        bands = render_bands(mi, dr, adapter, a.depth, a.spp, a.seed + 100000 * h, a.batch)
        seconds.append(time.time() - t)
        halves.append(bands.reshape(4, height, width, 3).astype(np.float32))
        print(f"{a.scene} R0 half {h} {seconds[-1]:.1f}s", flush=True)
    r = np.stack(halves)                                        # [2, 4, H, W, 3]
    np.savez_compressed(out / f"{a.scene}_R0.npz", R0=r[:, 1:], EMIT=r[:, 0], surface=pixel_rois(mi, dr, adapter))
    info = dict(scene=a.scene, depth=a.depth, spp_per_half=a.spp, seed=a.seed, resolution=[width, height], seconds=seconds,
                integrator="mitsuba path, max_depth 1 / 2 / 3 / depth + 1, rr_depth above max_depth, box pixel filter",
                mitsuba=mi.__version__, mean=dict(zip(("EMIT", "n1", "n2", "n3p"), r.mean(axis=(0, 2, 3, 4)).tolist())))
    (out / f"{a.scene}_R0.json").write_text(json.dumps(info, indent=1), encoding="utf8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
