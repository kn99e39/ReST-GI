"""dining_sizes.py FACTOR: the Dining Room with all patches FACTOR times as wide, every order composed (16), frame 0: without noise (64 samples, no Reconstructor) and as shown (4 samples): how much of its error the size of the patches makes"""
import os, sys, time
import default as D, dining, torch, numpy as np
from frame import N, to
from profile_moving import path_of
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
from coflo.training.global_training import load
from apply import srgb_psnr
from equal import errors
import json
f = float(sys.argv[1]); fine = set(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 else None      # fine: these surfaces alone are cut by the factor
_, meta = load(os.environ["COFLO153_MODEL"]); P = meta["settings"]
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
if fine is not None:
    from coflo.physical import mesh_scene as MS
    make = dining.MeshSceneAdapter
    def adapter(scene, size, budget=None, **k):
        big = {} if budget is None else MS.budget_sizes(scene, P["patch_size"], budget); names = [q.id() for q in scene.shapes()]; fits = {} if budget is None else MS.budget_sizes(scene, size * f, int(budget / f ** 2))
        return make(scene, size, sizes={n: fits.get(n, size * f) if n in fine else big.get(n, size) for n in names}, **k)
    dining.MeshSceneAdapter = adapter
room = dining.Room(N, N, P["patch_size"] * (f if fine is None else 1), None if P["budget"] is None else int(P["budget"] / (f ** 2 if fine is None else 1)), log=lambda s: None).compile(); room.place(path_of(0, 48)); r = room.renderer(None, links=P["links"], rays=P["rays"]); k = 0
while k < 8 or r.points.standing.count < r.points.standing.passes: to(room, k, 48), r.update(), r.image(1, 5); k += 1
t = []
for k in range(40): torch.cuda.synchronize(); a = time.perf_counter(); to(room, k, 48); r.update(view=dict(spp=4, seed=k)); r.image(4, k); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
F.coflo_total = every; torch.cuda.empty_cache(); to(room, 47, 48), r.update(), to(room, 0, 48), r.update(), r.update(); y = np.load(os.environ["COFLO153_REFERENCE"])["frame_0"].astype(np.float64); im = lambda x: x.cpu().numpy().reshape(N, N, 3).astype(np.float64)
c = np.mean([im(r.image(64, 1000 + 7 * j, reconstructor=None)[0]) for j in range(4)], 0); four = [im(r.image(4, 50 + j)[0]) for j in range(6)]; q = [srgb_psnr(x, y) for x in four]; e = errors(c, y)
import mitsuba as mi
room.adapter.catch_up(); sc = room.adapter.scene; i = mi.UInt32(np.arange(N * N)); ray, _ = sc.sensors()[0].sample_ray(0., .5, mi.Point2f((mi.Float(i % N) + .5) / N, (mi.Float(i // N) + .5) / N), mi.Point2f(.5)); si = sc.ray_intersect(ray); import drjit as dr
hit = np.array(dr.reinterpret_array_v(mi.UInt32, si.shape)); num = {int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(q_))[0]): q_.id() for q_ in sc.shapes()}; names = [x.shape_id for x in room.carrier.specs]; many = np.bincount(room.carrier.patch_surface.cpu().numpy(), minlength=len(names))
np.savez_compressed(f"C:/Projects/ReST-GI/results/coflo162/dining_{f:g}{'_some' if fine is not None else ''}.npz", clean=c.astype(np.float32), four=np.mean([x for x in four], 0).astype(np.float32), one=np.stack(four).astype(np.float32), y=y.astype(np.float32), surface=np.array([names.index(num.get(int(h), "")) if num.get(int(h), "") in names else -1 for h in hit]).reshape(N, N), names=np.array(names), many=many)
print(f"dining x {f}{' on ' + str(len(fine)) + ' surfaces' if fine is not None else ''}: {room.carrier.NP} patches, {np.median(t[10:]):.1f} ms without a generator | every order, 256 samples {srgb_psnr(c, y):.2f} dB, blocks {e.get('blocks', 0):.2f} %, light {e.get('light', 0):.2f} | 4 samples, Reconstructor {np.mean(q):.2f} dB | torch {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB", flush=True); sys.stdout.flush(); os._exit(0)
