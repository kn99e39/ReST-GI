"""Path-traced image of a scene, split as the second-hit readout splits it (coflo.rendering.transport_camera).

    python parts_reference.py PROTOCOL OUT.npz [--spp 1024] [--seed 7001] [--batch 8] [--focus N]

By the number of scattering events from the camera path's second surface x2 to the light: 1 = L2, 2 = the Single-flight state read at x2, 3 = the explicit part b_3,
4 and up = what the Global part stands for (up to the protocol's depth). Where the scene has glass objects (the protocol's entry "glass"), the path passes them up to
x2 without counting them (glass_through); from x2 on an excursion through an object counts like an event on a surface, as in the states. No state, no carrier lattice and no network takes part: every event is the scene's own
BSDF. Light that comes straight to a surface is a next-event estimate, light that comes through an object is met by the continued path.

Written: R0 [half, 3, H, W, 3] in the form of the references of WL140 (light of one event = L1, of two = L2, the rest: what the states hold at x2), EMIT and
tail (four events and more from x2) [half, H, W, 3], samples [H, W] per half, surface [H, W]. --focus N: N more samples a pixel where glass is seen first.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
NAMES = ("EMIT", "L1", "L2", "single", "explicit", "tail")


def trace(adapter, cam, last, spp, seed):
    """[NAMES, pixels, 3]: sums over the samples. cam: a TransportCamera of the adapter (its batch is the samples of a pass); last: events from x2 on."""
    import drjit as dr
    import mitsuba as mi
    from coflo.physical.emission import direct_light
    from coflo.physical.interop import compact, release_device_memory, rng
    from coflo.physical.tracing import among, dielectric_walk
    from coflo.rendering.transport_camera import PASSES
    scene, n = adapter.scene, cam.pixels
    sums = [dr.zeros(mi.Float64, len(NAMES) * n) for _ in range(3)]

    def add(part, on, value):
        on = on & dr.all(dr.isfinite(value))
        for c in range(3):
            dr.scatter_reduce(dr.ReduceOp.Add, sums[c], mi.Float64(dr.select(on, value[c], 0.)), part * n + pixel, on)

    part_of = lambda: dr.select(surfaces < 2, surfaces, dr.minimum(events, 4) + 1)
    done = 0
    while done < spp:
        batch = min(cam.batch, spp - done)
        adapter.reseed(seed * 100003 + done + 13)
        ray, pixel = adapter.rays(seed * 7919 + done, batch)
        gen, zero = rng(dr.width(pixel), seed * 104729 + done + 1), dr.zeros(mi.UInt32, dr.width(pixel))
        o, d, weight = mi.Point3f(ray.o), mi.Vector3f(ray.d), mi.Color3f(1.) + mi.Float(zero)
        surfaces, events, chance = mi.UInt32(zero), mi.UInt32(zero), dr.eq(zero, 0)     # surfaces met, events from x2 on, whether an emitter met now counts
        for _ in range(last + 2 * PASSES):
            si = scene.ray_intersect(mi.Ray3f(o, d))
            em = si.emitter(scene) if cam.environment else si.emitter(scene, si.is_valid())
            lit = chance & dr.neq(em, None) & (si.is_valid() | cam.environment)
            add(part_of(), lit, weight * dr.select(lit, em.eval(si, lit), 0.))
            index, ok = cam._carrier_hit(si, events < last, d)
            glass = ok & among(index, cam.diel)
            here = ok & ~glass
            surfaces = dr.select(here, surfaces + 1, surfaces)
            events = dr.select(ok & (surfaces >= 2), events + 1, events)
            response, wi = adapter.bind(si, here), dr.select(here, si.wi, mi.Vector3f(0, 0, 1))
            wl, value, light = direct_light(adapter, si, gen, here)
            to = si.to_local(wl)
            add(part_of(), light, weight * value * response.eval(wi, to, light & (to.z > 1e-7)))
            u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            wo, _, w, sampled = response.sample(wi, u1, u2, here)
            chance = glass | response.delta(here)
            following, heading, before = si.spawn_ray(si.to_world(wo)), d, weight
            dr.eval(si, index, glass, following, w, sampled, chance, surfaces, events, weight, d, gen.state, *sums)
            on, o, d, weight = here & sampled, mi.Point3f(following.o), mi.Vector3f(following.d), weight * w
            if cam.diel:
                p, wg, b, left = dielectric_walk(adapter, si, heading, gen, glass, mode=mi.TransportMode.Radiance, index=index)
                on |= glass & left
                o, d, weight = dr.select(glass, p + wg * 1e-4, o), dr.select(glass, wg, d), dr.select(glass, before * b, weight)
            keep = compact(on & (dr.max(weight) > 0))
            if not dr.width(keep):
                break
            o, d, weight = dr.gather(mi.Point3f, o, keep), dr.gather(mi.Vector3f, d, keep), dr.gather(mi.Color3f, weight, keep)
            surfaces, events, pixel = (dr.gather(mi.UInt32, x, keep) for x in (surfaces, events, pixel))
            chance = dr.gather(mi.Bool, chance, keep)
            part = mi.PCG32(size=dr.width(keep))
            part.state, part.inc = dr.gather(mi.UInt64, gen.state, keep), dr.gather(mi.UInt64, gen.inc, keep)
            gen = part
            dr.eval(o, d, weight, surfaces, events, pixel, chance, gen.state, gen.inc)
        done += batch
    out = torch.stack([x.torch() for x in sums], -1).view(len(NAMES), n, 3)
    release_device_memory()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("out")
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--focus", type=int, default=0)
    a = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)                    # wrong float32 sums on some cards (worklog 144, 4.9)
    import scenes
    import windows as W
    from coflo.rendering.transport_camera import TransportCamera
    from types import SimpleNamespace
    P = W.known_sizes(scenes.protocol(a.protocol), ROOT)
    adapter, begin = scenes.adapter(P, mi), time.time()
    width, height = adapter.resolution
    n, last = width * height, P["depth"] - 1
    carrier = SimpleNamespace(nphi=1, analytic=None, specs=adapter.specs)   # the camera asks no address here
    TransportCamera.kernel_address = False
    ray, pixel = adapter.rays(5, 4)
    index = mi.Int32(adapter.shape_index(adapter.scene.ray_intersect(ray))).torch().long()
    names = [s.shape_id for s in adapter.specs]
    glass, first = torch.zeros(n, dtype=torch.bool, device="cuda"), index.view(n, 4)[:, 0]
    for name in P.get("glass", ()):
        glass |= (index.view(n, 4) == names.index(name)).any(1)
    some = W.SomePixels(adapter, torch.nonzero(glass)[:, 0])
    halves, taken = [], torch.full((n,), float(a.spp), dtype=torch.float64, device="cuda")
    taken[glass] += a.focus
    for h in range(2):
        total = trace(adapter, TransportCamera(adapter, carrier, a.spp, a.seed + h, batch=a.batch, glass_through=bool(P.get("glass"))), last, a.spp, a.seed + h)
        if a.focus and len(some.pixels):
            together = max(1, min(a.focus, a.batch * n // len(some.pixels)))
            total += trace(some, TransportCamera(some, carrier, a.focus, a.seed + h + 50, batch=together, glass_through=True), last, a.focus, a.seed + h + 50)
        halves.append(total / taken[:, None])
        print(f"half {h}: {time.time() - begin:.0f} s, mean light " + "  ".join(f"{k} {float(x):.5f}" for k, x in zip(NAMES, halves[-1].mean((1, 2)))), flush=True)
    image = lambda x: x.view(height, width, 3).cpu().numpy().astype(np.float32)
    np.savez(a.out, R0=np.stack([np.stack([image(x[1]), image(x[2]), image(x[3:].sum(0))]) for x in halves]), EMIT=np.stack([image(x[0]) for x in halves]),
             tail=np.stack([image(x[5]) for x in halves]), low=np.stack([image(x[3:5].sum(0)) for x in halves]), samples=taken.view(height, width).cpu().numpy(),
             glass=glass.view(height, width).cpu().numpy(), surface=(first.view(height, width) < len(names)).cpu().numpy())
    Path(a.out).with_suffix(".json").write_text(json.dumps(dict(vars(a), seconds=time.time() - begin, glass_pixels=len(some.pixels), last=last)), encoding="utf8")
    print("OK", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
