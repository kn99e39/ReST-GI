"""reuse.py scene edits seed out.json: kept Global factors against all factors made again, after single random edits from the start pose, and both against the
explicit composition.

For every edit and every tolerance of coflo.transport.kept_factors, and with the factors of the start pose all kept whatever happened ("stale"):
  renewed          share of the patches whose factors were made again
  from new         distance of S E (the outgoing Global contribution of the kept factors) and of J (the light that all states send to every address, what the camera's
                   state is made from) from the same states with all factors made again
  from explicit    distance of the same states from those of the explicit composition at the same pose, for the kept and for the new factors
Distances are sums over the patches of the difference, over the sum of the reference: of the patch fluxes ("flux"), of the values at every address ("address"),
and the largest and the 99 % quantile over single patches.
"""

import sys

from lib149 import *                                            # noqa: F401,F403

from coflo.transport.kept_factors import KeptFactors

scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
TOLERANCES = (.02, .05, .1, .2, .4, None)                       # None: nothing is ever made again
r = Room(scene)
P, sp = int(r.car.NP), r.split
own = lambda v, nodes=INCIDENT: SplitField(sp, *nodes, values=v)


def distance(a, b, nodes):
    A, B, D = r.per_patch(a, nodes), r.per_patch(b, nodes), r.per_patch(a - b, nodes)
    lit = B > 1e-3 * B.mean()
    each = D[lit] / B[lit]
    return dict(flux=float((A - B).abs().sum() / B.sum()), address=float(D.sum() / B.sum()), q99=float(torch.quantile(each, .99)), max=float(each.max()))


def light(E1, E):
    """J = E1 + C S (E1 + E)."""
    return E1 + r.C(r.S(own(E1 + E), seen=False)).values


def explicit(s):
    """(S (e_3 + .. + e_(D - 2)), e_2 + .. + e_(D - 1)) of the orders e_1 = s, e_(k + 1) = C S e_k."""
    total = r.explicit(s)
    SE = r.S(total, seen=False).values
    x, J = s, None
    for k in range(2, r.depth):
        x = r.C(r.S(x, seen=False))
        J = x.values.clone() if J is None else J.add_(x.values)
    return SE, J


base = r.geometry()
start, before = r.b.config(), r.poses()
result = dict(scene=scene, seed=seed, patches=P, depth=r.depth, edits=[])
first = KeptFactors(r.gen, r.states).follow(base)
result["bytes"] = first.nbytes()
for label, name, amount, config in drawn(r, count, seed, start=start):
    r.stand(start)
    report = r.stand(config)
    geometry, s = r.geometry(), r.source(whole=True)
    E1 = r.C(r.S(s, seen=False)).values
    E = r.learned(geometry, s)
    SE, J = r.S(E, seen=False).values, light(E1, E.values)
    XSE, XJ = explicit(s)
    row = dict(label=label, object=name, amount=amount, links_kept=report["entries_kept"] / report["entries"], moved=float(r.moved(before).float().mean()),
               new=dict(explicit_SE=distance(SE, XSE, OUTGOING), explicit_J=distance(J, XJ, INCIDENT)), kept={})
    for tolerance in TOLERANCES:
        k = object.__new__(KeptFactors)
        k.__dict__.update({n: v.clone() if torch.is_tensor(v) else v for n, v in first.__dict__.items()})
        k.tolerance = float("inf") if tolerance is None else tolerance
        if tolerance is None:
            k.pose = geometry.x[:, :k.pose.shape[1]].clone()
        Ek = k.incident(geometry, s)
        got = k.report()
        a, c = r.S(Ek, seen=False).values, light(E1, Ek.values)
        row["kept"]["stale" if tolerance is None else str(tolerance)] = dict(
            renewed=got["renewed"] / P, largest_change=got["largest_change"], mean_change=got["mean_change"], SE=distance(a, SE, OUTGOING), J=distance(c, J, INCIDENT),
            explicit_SE=distance(a, XSE, OUTGOING), explicit_J=distance(c, XJ, INCIDENT))
        del a, c, Ek, k
    result["edits"].append(row)
    k = row["kept"]
    print(f"{scene} {label:22s} links kept {row['links_kept']:.3f} | generator against explicit: S E {row['new']['explicit_SE']['flux']:.4f} J {row['new']['explicit_J']['flux']:.4f} | "
          + " | ".join(f"{t}: renewed {v['renewed']:.3f} S E {v['SE']['flux']:.4f} J {v['J']['flux']:.4f} (explicit {v['explicit_SE']['flux']:.4f} {v['explicit_J']['flux']:.4f})" for t, v in k.items()), flush=True)
finish(out, result)
