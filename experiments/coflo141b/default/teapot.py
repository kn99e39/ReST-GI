"""teapot.py OUT: the Dining Room at frame 16 on the code and with the weights of the environment: the light that every patch sends, with the generator and with 16 orders composed; the patches of the teapot and the jug."""
import sys, json
import default as D                                                      # first (experiments/coflo155a)
import numpy as np, torch
from frame import to
from teach import fluxes
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
room, r = D.made("default"); car = room.carrier; kept = F.coflo_total; names = [s.shape_id for s in car.specs]; of = car.patch_surface[:car.NP].cpu().numpy(); out = {}
got, respond = [], K._respond


def spy(incident, *a, **how):                                           # the outgoing states that go on to the coupling: the first response, then all further ones
    x = respond(incident, *a, **how)
    if how.get("read", a[8] if len(a) > 8 else None) is None: got.append(fluxes(x)[0].double().sum(1))
    return x


to(room, 15, 48), r.update(); K._respond = spy; to(room, 16, 48), r.update(); ways = [x.clone() for x in got]; first = got[0]; got.clear(); print("states of the generator's way", len(ways), "their light", [round(float(x.sum()), 3) for x in ways])
F.coflo_total = lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=16, **how); torch.cuda.empty_cache()
r.state = None; to(room, 15, 48), to(room, 16, 48), r.update(); print("first response, one way against the other: %.4f" % float((got[0] - first).norm() / first.norm()), "states", len(got), "their light", [round(float(x.sum()), 3) for x in got])
whole = sum(got); last = ways[-1]; holds = float(last.sum()) > float(whole.sum()) * .8                  # whether the generator's last state holds the first response too
gen, ex = (last if holds else first + sum(ways[1:])), whole; print("the generator's last state holds the first response:", holds)
g, e = gen.sum(1).cpu().numpy(), ex.sum(1).cpu().numpy(); area = car.patch_area[:car.NP].cpu().numpy(); fx = r.coupling.patch_geometry(*r.local); F_, x = fx.F, fx.x.cpu().numpy()
print("all patches: generator / orders %.4f, off %.2f %%" % (g.sum() / e.sum(), 100 * np.linalg.norm(g - e) / np.linalg.norm(e)), "patches", car.NP)
by = sorted(((float(g[of == i].sum() - e[of == i].sum()), n, float(g[of == i].sum() / max(e[of == i].sum(), 1e-12)), int((of == i).sum())) for i, n in enumerate(names)), key=lambda q: -abs(q[0]))[:8]; print("by surface, generator less orders:", [(n, round(d, 4), round(q, 3), c) for d, n, q, c in by])
for n in ("Ceramic_0005", "Ceramic_0006", "Ceramic_0003"):
    i = names.index(n); on = np.nonzero(of == i)[0]; o = on[np.argsort(-e[on])][:14]; print(f"{n}: {len(on)} patches, light generator / orders {g[on].sum() / e[on].sum():.3f}, off {100 * np.linalg.norm((g - e)[on]) / np.linalg.norm(e[on]):.1f} %, patch size {car.specs[i].patch_size}")
    for p in o: print(f"   patch {p - on[0]:3d} area {area[p]:.4f} orders {e[p]:.4f} generator/orders {g[p] / e[p]:.3f} | normal {np.round(x[p, 3:6], 2).tolist()} open {x[p, -1]:.2f} own body {float(F_[p, on].sum()):.2f}")
np.savez_compressed(sys.argv[1], g=gen.cpu().numpy(), e=ex.cpu().numpy(), of=of, area=area, names=np.array(names), x=x); sys.stdout.flush(); D.dining.end()
