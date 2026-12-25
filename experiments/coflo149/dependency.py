"""dependency.py scene edits seed out.json: what makes the learned Global factors invalid after an edit, and how much of it the physics asks for.

1. Which dependency changes a patch's token (the token holds all that a patch's factors know of the scene, coflo.transport.kept_factors). The token recursion is
   run with some of its inputs as they were at the start pose and the others as they are after the edit:
     features   the patches' own features (position, normal, tangent, open share); the form factors as they were
     links 1    the form factors of the first round of messages alone (each patch sees its new neighbours' own features)
     links      the form factors of all rounds
     means      everything as it was, but for the means over all patches
     no means   everything new, but for the means over all patches
2. How far the Global transport to a patch changes: the rows of the operator that takes a source state to the incident Global state, seen through
   several source states that stay the same through the edit, so that only the operator changes (root mean square over them). Two kinds of sources:
     lamps      what the scene's lamps would give at other places, drawn at random (made at the start pose)
     signs      every patch with a unit irradiance and a random sign, which estimates the norm of a row without regard to the light of the scene
   For the operator made from the present links, order by order (the explicit composition, the physics on this discretisation), for the generator,
   and for the generator with the factors that coflo.transport.kept_factors keeps.
"""

import sys

from lib149 import *                                            # noqa: F401,F403

from coflo.transport.kept_factors import KeptFactors

scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
PROBES = 5
r = Room(scene)
P, car, sp = int(r.car.NP), r.car, r.split
unread = r.chain.unread if r.chain.on else torch.zeros(P, dtype=torch.bool, device="cuda")
boundary = torch.zeros(P, dtype=torch.bool, device="cuda")
for d in CP._domains(r.medium):
    boundary |= car.patch_surface == d.spec


def quantiles(v):
    v = v.double()
    return {k: float(torch.quantile(v, q)) for k, q in (("median", .5), ("q90", .9), ("q99", .99))} | {"max": float(v.max())}


def lamps():
    """PROBES source states of the start pose with every lamp of the scene somewhere else (up to 60 cm to every side)."""
    rng, start, out = np.random.default_rng([seed, 5]), r.b.config(), []
    while len(out) < PROBES:
        trial = {k: dict(v, pos=list(v["pos"])) for k, v in start.items()}
        for name in (n for n in start if n.startswith("light")):
            trial[name]["pos"] = [p + float(d) for p, d in zip(start[name]["pos"], rng.uniform(-.6, .6, 3) * (1, 1, .5))]
        if r.b.validate(trial)[0]:
            r.stand(trial)
            out.append(r.source())
    r.stand(start)
    return out


def signs():
    """PROBES source states with their moments: unit irradiance per patch, the same radiance from every direction, one random sign per patch and draw."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    from coflo.transport.generator import bin_moment_basis
    from coflo.transport.split_states import node_shares
    s, a = INCIDENT
    axis = torch.full((s,), 1 / (s - 1), dtype=torch.float64, device="cuda")
    axis[0] *= .5
    axis[-1] *= .5
    place = (axis[:, None] * axis[None]).reshape(-1)                                                            # [s^2], sums to one
    way = node_shares(car.nz, car.nphi, a).view(car.nz, 1, a * a).expand(-1, car.nphi, -1).reshape(car.NB, a * a)       # [NB, a^2], sums to one
    whole = (place[None, :, None] * way[:, None, :]).float()                                                    # [NB, s^2, a^2]
    basis = bin_moment_basis(s, a, "cuda")
    moments = torch.einsum("rn,bn->br", basis, whole.reshape(car.NB, -1))
    for _ in range(PROBES):
        sign = (torch.randint(0, 2, (P,), device="cuda", generator=gen) * 2 - 1).float() * car.patch_area.float() * (~unread)
        x = r.states.incident(moments=True)
        x.flat.copy_((sign[sp.flat_patches][:, None] * place.float())[..., None].expand_as(x.flat))
        if x.full is not None:
            v = x.full.values.view(len(sp.full_patches), -1, 3)
            for first in range(0, len(v), 64):
                v[first:first + 64] = (sign[sp.full_patches[first:first + 64]][:, None] * whole.reshape(1, -1))[..., None]
        x.moments.copy_((sign[:, None] * moments.reshape(1, -1)).view(-1, 1).expand(-1, 3))
        yield x


def look(field):
    """[NP, 49 + 64, 3]: an incident state as the flux per spatial node and, where the patch keeps the direction, per direction bin."""
    n = INCIDENT[0] ** 2
    got = torch.zeros((P, n + car.NB, 3), dtype=torch.float32, device="cuda")
    if len(sp.flat_patches):
        got[sp.flat_patches, :n] = field.flat
    if field.full is not None:
        v = field.full.values.view(len(sp.full_patches), car.NB, n, -1, 3)
        for first in range(0, len(v), 64):
            at, part = sp.full_patches[first:first + 64], v[first:first + 64].sum(3)
            got[at, :n], got[at, n:] = part.sum(1), part.sum(2)
    return got


squares = lambda v: v.view(P, -1).square().sum(1).double()
held = dict(lamps=lamps(), signs=None)
sources_of = lambda kind: signs() if held[kind] is None else held[kind]                      # (the signs are made anew each time: a state of the near room is large)
kept = KeptFactors(r.gen, r.states)
start, geometry0 = r.b.config(), r.geometry()
kept.follow(geometry0)
tokens0, means0 = recursion(r.net, geometry0.x, geometry0.F)
explicit0 = {k: [look(r.explicit(x)) for x in sources_of(k)] for k in held}
learned0 = {k: [look(r.learned(geometry0, x)) for x in sources_of(k)] for k in held}
result = dict(scene=scene, seed=seed, patches=P, depth=r.depth, tolerance=kept.tolerance, probes=PROBES, edits=[])
ratio = lambda change, size: (change / size.clamp_min(1e-300)).sqrt()
use = ~unread & (sum(squares(v) for v in explicit0["signs"]) > 0) & ~(torch.zeros_like(unread) if r.zero is None else r.zero)
F0, x0 = geometry0.F, geometry0.x
before = r.poses()
for label, name, amount, config in drawn(r, count, seed, start=start):
    r.stand(start)                                                                          # so that the links kept are those of this edit alone
    report = r.stand(config)
    geometry = r.geometry()
    F, x = geometry.F, geometry.x
    moved = r.moved(before)
    on = ~moved & use                                                                       # the patches that stand still
    tokens, means = recursion(r.net, x, F)
    size = torch.linalg.vector_norm(tokens0[-1], dim=1)
    change = lambda t: torch.linalg.vector_norm(t - tokens0[-1], dim=1) / size
    full = change(tokens[-1])
    row = dict(label=label, object=name, amount=amount, links_kept=report["entries_kept"] / report["entries"], moved=int(moved.sum()), standing=int(on.sum()),
               directions_changed=quantiles(.5 * (F - F0).abs().sum(1)[on]), token=quantiles(full[on]), renewed_standing=float((full[on] > kept.tolerance).float().mean()))

    def only(what, x_, F_, means_):
        """The token recursion with these inputs; F_: the form factors of every round."""
        t = r.net.inp(x_)
        for l in range(r.net.rounds):
            g = r.net.glb[l](t).mean(0, keepdim=True) if means_ is None else means_[l]
            t = t + r.net.upd[l](torch.cat([t, F_[l] @ r.net.msg[l](t), g.expand_as(t)], 1))
        c = change(t)[on]
        row[what] = dict(quantiles(c), renewed=float((c > kept.tolerance).float().mean()))

    n = r.net.rounds
    only("features", x, [F0] * n, means0)
    only("links_1", x0, [F] + [F0] * (n - 1), means0)
    only("links", x0, [F] * n, means0)
    only("means", x0, [F0] * n, means)
    only("no_means", x, [F] * n, means0)
    # the rows of the operators
    factors = object.__new__(KeptFactors)
    factors.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in kept.__dict__.items()})
    row["renewed"] = factors.follow(geometry).renewed / P
    f = lambda d: f"{d['median']:.4f}/{d['q90']:.4f}"
    print(f"{scene} {label:22s} links kept {row['links_kept']:.3f} | tokens of standing patches (median/90 %) {f(row['token'])}: features {f(row['features'])} links 1 {f(row['links_1'])} "
          f"links {f(row['links'])} means {f(row['means'])} without means {f(row['no_means'])} | renewed {row['renewed']:.3f}", flush=True)
    for kind in held:
        dx, sx, dl, sl, dk, lx = (torch.zeros(P, dtype=torch.float64, device="cuda") for _ in range(6))
        for k, probe in enumerate(sources_of(kind)):
            e, l = look(r.explicit(probe)), look(r.learned(geometry, probe))
            dx += squares(e - explicit0[kind][k])
            sx += squares(e)
            dl += squares(l - learned0[kind][k])
            sl += squares(l)
            lx += squares(l - e)
            dk += squares(look(factors.incident(geometry, probe)) - l)
        rows = dict(explicit=ratio(dx, sx), learned=ratio(dl, sl), kept_against_new=ratio(dk, sl), learned_against_explicit=ratio(lx, sx))
        got = {what: dict(quantiles(v[on]), **{f"over_{t}": float((v[on] > t).float().mean()) for t in (.01, .03, .1)}) for what, v in rows.items()}
        # do the patches that need it get new factors? rank agreement of a patch's token change with the change of its physical row
        a, b = (torch.argsort(torch.argsort(v[on])).double() for v in (full, rows["explicit"]))
        got["agreement"] = float(torch.corrcoef(torch.stack((a, b)))[0, 1])
        row[kind] = got
        print(f"    {kind}: rows of the operator changed by: explicit {f(got['explicit'])} learned {f(got['learned'])} | kept factors off by {f(got['kept_against_new'])}, the generator off by "
              f"{f(got['learned_against_explicit'])} | over 3 %: explicit {got['explicit']['over_0.03']:.3f} learned {got['learned']['over_0.03']:.3f} | agreement {got['agreement']:.2f}", flush=True)
    result["edits"].append(row)
finish(out, result)
