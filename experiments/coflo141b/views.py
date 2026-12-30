"""views.py SCENE OUT.npz CARRIER ..: the patch under every pixel of a scene's camera (at the pose it was loaded at, through glass that is no surface of interest) for several partitions."""
import sys
import numpy as np
import coflo                                                            # noqa: F401  (first)
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr, torch
file, out, W, H = sys.argv[1], sys.argv[2], 1280, 720; sc = mi.load_file(file); C = [torch.load(p, map_location="cuda", weights_only=False)["carrier"] for p in sys.argv[3:]]
size = sc.sensors()[0].film().size(); W, H = 1280, int(1280 * size[1] / size[0]); i = dr.arange(mi.UInt32, W * H); ray, _ = sc.sensors()[0].sample_ray(0., .5, mi.Point2f((mi.Float(i % W) + .5) / W, (mi.Float(i // W) + .5) / H), mi.Point2f(.5)); eq = dr.eq if hasattr(dr, "eq") else (lambda a, b: a == b)
num = lambda s: int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(s))[0]); names = {num(s): s.id() for s in sc.shapes()}; have = {s.shape_id for s in C[0].specs}; skip = [k for k, n in names.items() if n not in have or n == "Glass"]
for _ in range(8):
    si = sc.ray_intersect(ray); w = dr.reinterpret_array_v(mi.UInt32, si.shape); on = mi.Bool(False)
    for k in skip: on |= eq(w, k)
    on &= si.is_valid(); ray = mi.Ray3f(ray.o + ray.d * dr.select(on, si.t + 1e-4, 0.), ray.d)
    if not np.array(on).any(): break
si = sc.ray_intersect(ray); which, prim = (v.torch().long() for v in (dr.reinterpret_array_v(mi.UInt32, si.shape), si.prim_index)); x = torch.stack([si.p.x.torch(), si.p.y.torch(), si.p.z.torch()], 1).double(); cosine = np.abs((si.n.x * ray.d.x + si.n.y * ray.d.y + si.n.z * ray.d.z).torch().cpu().numpy())
mesh, got = np.full(W * H, -1), [np.full(W * H, -1) for _ in C]
for k, n in names.items():
    on = torch.nonzero(which == k)[:, 0]
    if not len(on) or n not in have: continue
    mesh[on.cpu().numpy()] = C[0].index[n]
    for g, c in zip(got, C):
        s = c.index[n]
        if s in c._charts: ch, _, inv = c._rest(s); inv = inv.to(x); g[on.cpu().numpy()] = ch.locate(x[on] @ inv[:3, :3].T + inv[:3, 3], prim=prim[on])[0].cpu().numpy()
        else: g[on.cpu().numpy()] = 0
np.savez_compressed(out, mesh=mesh.reshape(H, W), cosine=cosine.reshape(H, W), names=np.array([s.shape_id for s in C[0].specs]), **{f"p{j}": g.reshape(H, W) for j, g in enumerate(got)}); print("OK", W, H, flush=True)
import os; os._exit(0)
