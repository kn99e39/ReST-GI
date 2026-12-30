"""bright.py: BMW27 on the carrier of with_carrier.py: the block of pixels around (140, 172), 1024 samples: which part of the light is bright there (n = 1 of the camera, or the states), which patch it lies on, and how that patch stands beside its neighbours."""
from scene import *                                                     # noqa: F401,F403  (first)
from coflo.rendering import first_hit as F
from coflo.transport.compose import explicit_total
F.coflo_total = lambda *a, generator=None, geometry=None, **how: explicit_total(*a, orders=16, **how)
s = Scene("bmw27").compile(); W, H = s.adapter.resolution; car = s.carrier; s.place({}); r = F.FirstHitRenderer(s.adapter, car, s.operators, s.spatial, None, (s.features, s.frame), clusters=True, reconstructor=None, price=4e-4); r.update(); P = {}
for k in range(64):
    p = r.image(4, 500 + k)[1]
    for q in ("EMIT", "L1", "H"): P[q] = P.get(q, 0) + p[q].float().view(H, W, 3)[138:144, 169:176].cpu().numpy() / 64
for q in P: print(q, "\n", P[q].max(2).round(2))
view = seen(s) if "seen" in globals() else None
if view is not None:
    ids = sorted(set(np.asarray(view).reshape(H, W)[138:144, 169:176].reshape(-1).tolist())); ex = r.coupling.exposure; bare = ex.exposed.cpu().numpy(); a = car.patch_area.cpu().numpy(); chain = np.zeros(len(car.specs), bool); chain[np.asarray(torch.as_tensor(r.chains.surfaces).cpu())] = True
    for g in ids:
        if g >= 0: k = int(car.patch_surface[g]); print("patch", g, car.specs[k].shape_id, "area / nominal %.5f" % (a[g] / .0625), "bare %.3f" % bare[g], "chain surface", bool(chain[k]))
sys.stdout.flush(); os._exit(0)
