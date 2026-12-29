"""ship_orders.py: the Spaceship (budget 256, canopy, at frame 0): the light that every surface sends, order by order (b_1 = q, b_2, .., b_6), by the renderer's composition (repeated coupling) beside packets traced from the emitters; by surface, by
patch and in all. The traced ones first: Dr.Jit needs room that the renderer takes."""
import faulthandler, sys; faulthandler.dump_traceback_later(105, exit=True)
from ship import *                                                      # noqa: F401,F403
from coflo.rendering import first_hit as F
from coflo.training.targets import probe_states
from coflo.transport import compose as K
s = Ship(True).compile(); car = s.carrier; s.place(path_of(0), mitsuba=True); N = 6


class PatchFlux:
    def __init__(self): self.values = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda")
    def add(self, patch, bins, q, flux): self.values.index_add_(0, patch, flux.double())
    def divide_(self, v): self.values /= v; return self


traced, t = [{k: PatchFlux() for k in ["s", "E1", *(f"b{n}" for n in range(1, N + 1))]} for _ in range(2)], time.time()
for h in (0, 1): probe_states(s.adapter, car, traced[h], N, 1 << 19, 4, 5000 + 100 * h)
say(f"traced 2 x 4 x 2^19 packets in {time.time() - t:.0f} s"); d = s.canopy(); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); got = {}; split = r.states.split


def flux_of(x):
    """[NP, 3]: what a split state holds of flux on every patch"""
    f = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda"); f[split.flat_patches] = x.flat.view(len(split.flat_patches), -1, 3).double().sum(1)
    if x.full is not None: v, rows, _ = x.rows(split.full_patches); f[split.full_patches] = v[rows].reshape(len(split.full_patches), -1, 3).double().sum(1)
    with torch.no_grad():
        for part, z in zip(split.parts, x.held):
            nodes = torch.zeros((len(part.patches), 3), dtype=torch.float64, device="cuda")
            for some in torch.arange(len(part.patches), device="cuda").split(64):
                if x.nodes[1] == 11: v = torch.zeros((len(some), car.NB, 25, 121, 3), device="cuda"); part.op.table(z[some], v); nodes[some] = v.double().sum((1, 2, 3))
            f[part.patches] = nodes
    return f


respond, couple = K._respond, K._couple
def spy_respond(incident, *a, **how):
    out = respond(incident, *a, **how)
    if how.get("read", a[8] if len(a) > 8 else None) is None: got.setdefault("b", []).append(flux_of(out).clone())
    return out
K._respond = spy_respond; F.coflo_total = lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=N + 1, **how); r.update(); K._respond = respond; say("states", len(got["b"]), "outgoing")
lum = lambda v: v.mean(1); A, B = ({k: v.values for k, v in q.items()} for q in traced); kinds = dict(ship=~s.clear & torch.tensor([not car.specs[i].shape_id.startswith("Backdrop") for i in range(len(car.specs))], device="cuda")[car.patch_surface], backdrop=torch.tensor([car.specs[i].shape_id.startswith("Backdrop") for i in range(len(car.specs))], device="cuda")[car.patch_surface], canopy=s.clear)
for n in range(1, N + 1):
    x, a, b = lum(got["b"][n - 1]), lum(A[f"b{n}"]), lum(B[f"b{n}"]); m = (a + b) / 2
    print(f"order {n}: " + " | ".join(f"{k}: ours / traced {float(x[on].sum() / m[on].sum()):.3f}, off by patch {100 * float((((x - a) * (x - b))[on].sum().clamp_min(0) / (a * b)[on].sum()).sqrt()):.0f} %, noise {100 * float((a - b)[on].norm() / 2 / m[on].norm()):.0f} %" for k, on in kinds.items()), flush=True)
x, m = sum(lum(v) for v in got["b"][1:]), sum(lum(A[f"b{n}"] + B[f"b{n}"]) / 2 for n in range(2, N + 1)); rows = []
for i, spec in enumerate(car.specs): on = car.patch_surface == i; rows.append((float(x[on].sum() - m[on].sum()), spec.shape_id, float(x[on].sum()), float(m[on].sum()), int(on.sum())))
print("orders 2 to 6, the surfaces with the largest excess:"); [print(f"  {n:22s} ours {a:.4f} traced {b:.4f} ({p} patches)") for _, n, a, b, p in sorted(rows, reverse=True)[:14]]
torch.save(dict(ours=[v.cpu() for v in got["b"]], traced=[{k: v.cpu() for k, v in q.items()} for q in (A, B)]), "C:/Projects/ReST-GI/results/spaceship/ship_orders.pt"); os._exit(0)
