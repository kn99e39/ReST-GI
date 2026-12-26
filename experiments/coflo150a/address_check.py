"""address_check.py: the kernel's address of hits on the Dining Room's meshes against the charts' own (SurfaceCarrier.address_by_charts), at the loaded poses and after the five groups moved: camera hits and
hits of rays scattered from them; and the time of both."""
import sys
import time

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import torch
from coflo.geometry.mesh_address import mesh_address
from coflo.physical.interop import index_torch, to_torch3

room = dining.Room(512, 512, .8, log=lambda s: None)
a, car, wait = room.adapter, room.carrier, torch.cuda.synchronize


def hits(seed):
    """(surface, prim, point, direction away) of the camera's first hits and of the hits of rays scattered from them at random."""
    ray, _ = a.rays(seed, 1)
    out = []
    for bounce in range(2):
        si = a.scene.ray_intersect(ray)
        index = a.shape_index(si)
        ok = si.is_valid() & (index < len(a.specs))
        keep = torch.nonzero(ok.torch().bool())[:, 0]
        out.append((index_torch(index)[keep], index_torch(si.prim_index)[keep], to_torch3(si.p).double()[keep], -to_torch3(ray.d).double()[keep]))
        gen = mi.PCG32(size=dr.width(ray.d), initstate=seed + 17)
        w = mi.warp.square_to_cosine_hemisphere(mi.Point2f(gen.next_float32(), gen.next_float32()))
        ray = si.spawn_ray(si.to_world(dr.select(si.wi.z > 0, w, -w)))
    return tuple(torch.cat(x) for x in zip(*out))


fast = mesh_address(car)
print("surfaces with tables:", len(fast.surfaces), "of", len(car.specs), flush=True)
for name, v in (("loaded poses", None), ("five groups moved", (.9, .15, .2, .3, .8)), ("moved again", (.1, .8, .9, .9, .5))):
    if v is not None:
        room.place(v)
    surface, prim, point, w = hits(7)
    for _ in range(2):
        wait(); t0 = time.perf_counter(); new = car.address(surface, point, w, prim); wait(); t1 = time.perf_counter()
    old = car.address_by_charts(surface, point, w, prim); wait(); t2 = time.perf_counter()
    same = new[0] == old[0]
    on = same & (new[1] == old[1])
    print(f"{name}: {len(surface):,} hits, the kernel answered {fast.answered / len(surface):.4f}; {1e3 * (t1 - t0):.1f} ms against {1e3 * (t2 - t1):.1f} ms; another patch on {int((~same).sum())}, another bin on {int((same & ~on).sum())};"
          f" largest difference of u, v {float((new[2] - old[2])[same][:, :2].abs().max()):.2e}, of zz, pp where the bin is the same {float((new[2] - old[2])[on][:, 2:].abs().max()):.2e}, of the cosine {float((new[3] - old[3]).abs().max()):.2e}", flush=True)
    if int((~same).sum()):
        k = torch.nonzero(~same)[:8, 0]
        print("   differing:", [(int(surface[i]), int(prim[i]), int(new[0][i]), int(old[0][i]), [round(float(x), 6) for x in new[2][i, :2]], [round(float(x), 6) for x in old[2][i, :2]]) for i in k])
sys.stdout.flush()
dining.end()
