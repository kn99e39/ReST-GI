"""swap.py OUT: frame 16: the light with the generator in place of the composed one on some surfaces only (all others send what 16 orders give): which surface's learned light makes the teapot too bright."""
import sys, os
import default as D                                                      # first
import numpy as np, torch
from frame import to, N
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
room, r = D.made("default"); car = room.carrier; kept, respond = F.coflo_total, K._respond; y = np.load(os.environ["COFLO153_REFERENCE"])["frame_1"].astype(float); names = [s.shape_id for s in car.specs]; of = car.patch_surface[:car.NP].cuda().long()
passes = lambda how, a: how.get("read", a[8] if len(a) > 8 else None) is None
whole, use, count = None, None, 0


def orders(incident, *a, **how):
    global whole
    x = respond(incident, *a, **how)
    if passes(how, a):
        if whole is None: whole = [x.flat.clone(), *(z.clone() for z in x.held)]
        else:
            whole[0] += x.flat
            for u, v in zip(whole[1:], x.held): u += v
    return x


def mixed(incident, *a, **how):                                         # the second state that goes on is q + G of the generator
    global count
    x = respond(incident, *a, **how)
    if passes(how, a):
        count += 1
        if count == 2:
            sp = x.split; f = ~use[sp.flat_patches]; x.flat[f] = whole[0][f].to(x.flat.dtype)
            for part, z, w in zip(sp.parts, x.held, whole[1:]): h = ~use[part.patches]; z[h] = w[h].to(z.dtype)
    return x


def shown():
    global count
    count = 0; to(room, 15, 48), to(room, 16, 48), r.update()
    return r.image(16, 1000, reconstructor=None)[0].cpu().numpy().reshape(N, N, 3).astype(float)
c = (slice(278, 298), slice(214, 236)); light = lambda x: x[c].mean() / y[c].mean()
to(room, 15, 48), r.update(); F.coflo_total = lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=16, **how); K._respond = orders; base = light(shown()); print("orders", round(base, 4), flush=True)
F.coflo_total, K._respond = kept, mixed; use = torch.zeros(car.NP, dtype=torch.bool, device="cuda"); none = light(shown()); use[:] = True; full = light(shown()); print("all surfaces composed, by this way", round(none, 4), "all learned", round(full, 4), flush=True)
rows, seen = [], {}
groups = {}
for i, n in enumerate(names): groups.setdefault(n if n.startswith(("Ceramic", "Painted", "WhiteMarble", "Walls", "Floor")) else n.rsplit("_", 1)[0], []).append(i)
for g, ix in groups.items(): use = torch.isin(of, torch.tensor(ix, device="cuda")); rows.append((light(shown()) - none, g, int(use.sum())))
rows.sort(key=lambda q: -abs(q[0])); print("learned on one group alone, change of the teapot's light:", [(g, round(v, 4), n) for v, g, n in rows[:9]], flush=True)
g = rows[0][1]; of1 = torch.nonzero(torch.isin(of, torch.tensor(groups[g], device="cuda")))[:, 0]; best = []
for p in of1.tolist()[:40]: use = torch.zeros_like(use); use[p] = True; best.append((light(shown()) - none, p - int(of1[0]), float(car.patch_area[p])))
best.sort(key=lambda q: -abs(q[0])); print("patches of", g, ":", [(p, round(v, 4), round(a, 4)) for v, p, a in best[:8]]); sys.stdout.flush(); D.dining.end()
