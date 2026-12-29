"""ship_total.py: the Spaceship (budget 256, canopy, frame 0): all the light that the surfaces off the chains send (every order, a chain of narrow lobes or glass counts as none), by the renderer's repeated coupling beside packets traced from the
emitters: 2 x 24 launches of 2^20. By groups, by surface, by patch."""
import faulthandler, sys; faulthandler.dump_traceback_later(112, exit=True)
from ship import *                                                      # noqa: F401,F403
from coflo.rendering import first_hit as F
from coflo.training.targets import probe_states
from coflo.transport import compose as K
s = Ship(True).compile(); car = s.carrier; s.place(path_of(0), mitsuba=True); DEPTH = 12


class PatchFlux:
    def __init__(self): self.values = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda")
    def add(self, patch, bins, q, flux): self.values.index_add_(0, patch, flux.double())
    def divide_(self, v): self.values /= v; return self


halves, t = [], time.time()
for h in (0, 1):
    q, rest = PatchFlux(), PatchFlux(); probe_states(s.adapter, car, dict(q=q, **{f"b{n}": PatchFlux() for n in ()}, **{f"b{n}": rest for n in range(2, DEPTH + 1)}), DEPTH, 1 << 20, 24, 9000 + 100 * h); halves.append((q.values, rest.values))
say(f"traced 2 x 24 x 2^20 packets in {time.time() - t:.0f} s"); d = s.canopy(); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); got, split = [], r.states.split


def flux_of(x):
    f = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda"); f[split.flat_patches] = x.flat.view(len(split.flat_patches), -1, 3).double().sum(1)
    for part, z in zip(split.parts, x.held):
        for some in torch.arange(len(part.patches), device="cuda").split(64): v = torch.zeros((len(some), car.NB, 25, 121, 3), device="cuda"); part.op.table(z[some], v); f[part.patches[some]] = v.double().sum((1, 2, 3))
    return f


respond = K._respond
def spy(incident, *a, **how):
    out = respond(incident, *a, **how)
    if how.get("read", a[8] if len(a) > 8 else None) is None: got.append(flux_of(out))
    return out
K._respond = spy; F.coflo_total = lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=DEPTH + 1, **how); r.update(); K._respond = respond; say(len(got), "outgoing states")
names = [x.shape_id for x in car.specs]; lum = lambda v: v.mean(1); chain = torch.zeros(len(names), dtype=torch.bool, device="cuda") if r.chains is None else r.chains.surfaces.bool().to("cuda"); off = ~chain[car.patch_surface]; back = torch.tensor([n.startswith("Backdrop") for n in names], device="cuda")[car.patch_surface]
print("chain surfaces", int(chain.sum()), "of", len(names), "| patches off the chains: ship", int((off & ~back).sum()), "backdrop", int((off & back).sum()))
for what, x, m0, m1 in (("first response (q)", got[0], halves[0][0], halves[1][0]), ("all further ones", sum(got[1:]), halves[0][1], halves[1][1])):
    x, a, b = lum(x), lum(m0), lum(m1); m = (a + b) / 2
    for k, on in (("ship", off & ~back), ("backdrop", off & back)): print(f"{what:20s} {k:9s} ours / traced {float(x[on].sum() / m[on].sum()):.3f} | off by patch {100 * float((((x - a) * (x - b))[on].sum().clamp_min(0) / (a * b)[on].sum()).sqrt()):.0f} %, noise {100 * float((a - b)[on].norm() / 2 / m[on].norm()):.0f} %", flush=True)
rows = [(float(x[on].sum()), float(m[on].sum()), float((a - b)[on].sum().abs() / 2), n, int(on.sum())) for i, n in enumerate(names) if not bool(chain[i]) and not n.startswith("Backdrop") for on in (car.patch_surface == i,)]
print("further ones, by surface (ours, traced +- noise, ratio):"); [print(f"  {n:22s} {u:.4f}  {v:.4f} +- {w:.4f}  {u / max(v, 1e-9):6.2f}  ({p} patches)") for u, v, w, n, p in sorted(rows, key=lambda q: -abs(q[0] - q[1]))[:16]]
torch.save(dict(ours=[v.cpu() for v in got], traced=[tuple(v.cpu() for v in q) for q in halves], chain=chain.cpu()), "C:/Projects/ReST-GI/results/spaceship/ship_total.pt"); os._exit(0)
