"""cover_orders.py reference.npz out.npz: LR3 at rest with every order of the light by repeated coupling (16; no generator), with the cover of the patches as before worklog 158B (a sofa's back before a wall counts as covered by the room) and by its
rule, against path tracing of all light: what of it shows in the picture, and how much of every surface counts as covered."""
import gc, os, sys
import coflo, coflo.transport.split_states as split_states
if not hasattr(split_states, "smallest_patches"): split_states.smallest_patches = None
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/coflo140b")
from fast import Scene, mi, np, torch                                   # noqa: E402
from coflo.rendering import first_hit as F                              # noqa: E402
from coflo.transport import exposure as X                               # noqa: E402
from coflo.transport.compose import explicit_total                      # noqa: E402
F.coflo_total = lambda *a, generator=None, geometry=None, **how: explicit_total(*a, orders=16, **how)
s = Scene("lr3").compile(); W, H = s.adapter.resolution; car = s.carrier; z = np.load(sys.argv[1]); print({k: z[k].shape for k in z.files}, flush=True); y = z["R0"].sum(1).mean(0).astype(np.float64); on = z["surface"].astype(bool); out = {}
take = X.ShapeCover.take
blocks = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3)); full = blocks(on[..., None].repeat(3, -1).astype(float))[..., 0] > .99
for name in ("before", "now"):
    def took(self, scene):
        take(self, scene)
        if name == "before" and scene is not None: self.nobody = torch.full((len(scene.shape_ids),), -1, dtype=torch.int32, device="cuda"); self.bodies.set(place=self.nobody)
    X.ShapeCover.take = took; r = F.FirstHitRenderer(s.adapter, car, s.operators, s.spatial, None, (s.features, s.frame)); r.update(); ex = r.coupling.exposure
    share = ((1 - ex.exposed).double() * car.patch_area).float(); per = {x.shape_id: round(100 * float(share[car.patch_surface == k].sum() / car.patch_area[car.patch_surface == k].sum()), 1) for k, x in enumerate(car.specs)}
    parts = [r.image(32, 50 + k, reconstructor=None)[1] for k in range(4)]; x = sum((p["L1"] + p["H"]).cpu().numpy() for p in parts).reshape(H, W, 3) / 4; out[name] = x.astype(np.float32); a, b = blocks(x)[full], blocks(y)[full]
    print(f"{name:7s} blocks off {100 * np.sqrt(((a - b) ** 2).mean()) / b.mean():.2f} %, light {100 * x[on].mean() / y[on].mean():.2f} % | covered, % of a surface: { {k: v for k, v in sorted(per.items(), key=lambda q: -q[1]) if v > .3} }", flush=True)
    r = ex = parts = None; gc.collect(); torch.cuda.empty_cache()
np.savez(sys.argv[2], reference=y.astype(np.float32), **out); os._exit(0)
