"""Path-traced image of the Lego scene split by interaction order, with the package's physical walks and no states: the
camera pass of TransportCamera continued to the last order of the protocol. An excursion through the medium or a glass part
is one interaction, as in the composition. Order n of this image is the target of the bands of `lego_run.py state`:
1 = L1, 2 = L2, 3 = b2, 4 and up = b3p.

    python path_orders.py PROTOCOL OUT.npz [--spp 256] [--seed 1] [--offset 1e-5] [--batch 16]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import lego_run as R
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("out")
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--offset", type=float, default=None, help="step off the medium boundary, in place of the scene's")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    L = R.Lego(P)
    import drjit as dr
    import mitsuba as mi
    from coflo.physical.emission import direct_light
    from coflo.physical.interop import release_device_memory, rng
    from coflo.rendering.transport_camera import TransportCamera
    ad, orders, pixels = L.adapter, P["depth"], P["resolution"] ** 2
    if a.offset is not None:
        ad.medium["offset"] = a.offset
    cam = TransportCamera(ad, L.car, a.spp, a.seed, batch=a.batch, medium_excursion=True, connect=True)
    total = torch.zeros(orders + 1, pixels, 3, dtype=torch.float64, device="cuda")      # [0]: emitter seen directly
    square = torch.zeros_like(total)
    t, done = time.time(), 0
    while done < a.spp:
        band = torch.zeros_like(total)
        ad.reseed(a.seed * 100003 + done + 13)
        ray, pixel = ad.rays(a.seed * 7919 + done, cam.batch)
        gen = rng(dr.width(pixel), a.seed * 104729 + done + 1)
        weight, active = mi.Color3f(1.), dr.full(mi.Bool, True, dr.width(pixel))
        for n in range(1, orders + 1):
            si = ad.scene.ray_intersect(ray, active)
            if n == 1:
                em = si.emitter(ad.scene, si.is_valid())
                seen = si.is_valid() & dr.neq(em, None)
                cam._add(band[0], seen, dr.select(seen, em.eval(si, seen), 0.), pixel)
            index, ok = cam._carrier_hit(si, active, ray.d)
            here = cam._surface(index, ok)
            response, wi = ad.bind(si, here), dr.select(here, si.wi, mi.Vector3f(0, 0, 1))
            wl, value, lit = direct_light(ad, si, gen, here)
            f = response.eval(wi, si.to_local(wl), lit & (si.to_local(wl).z > 1e-7))
            cam._add(band[n], lit, weight * value * f, pixel)
            u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            wo, _, w, sampled = response.sample(wi, u1, u2, here)
            on = sampled & here
            following = si.spawn_ray(si.to_world(wo))
            rc, bw, cont = cam._excursion_light(si, index, ray.d, gen, ok & cam._optical(index), weight, band[n], pixel)
            ray = mi.Ray3f(dr.select(cont, rc.o, following.o), dr.select(cont, rc.d, following.d))
            weight = weight * dr.select(cont, bw, dr.select(on, w, 0.))
            active = on | cont
            dr.eval(ray, weight, active, gen)
        total += band
        square += (band / cam.batch) ** 2
        done += cam.batch
    release_device_memory()
    batches = done // cam.batch
    mean = total / done
    var = (square / batches - mean ** 2).clamp_min(0) / max(batches - 1, 1)
    np.savez_compressed(a.out, orders=mean.cpu().numpy().astype(np.float32), var=var.cpu().numpy().astype(np.float32), spp=done,
                        offset=float(ad.medium["offset"]), seconds=time.time() - t)
    s = mean.sum(1)
    print(f"{done} spp, {time.time() - t:.1f} s, offset {ad.medium['offset']}, total {s.sum(0).cpu().numpy().round(1)} se {var.sum((0, 1)).sqrt().cpu().numpy().round(2)}")
    for n in range(orders + 1):
        print(n, s[n].cpu().numpy().round(2), "se", var[n].sum(0).sqrt().cpu().numpy().round(2))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
