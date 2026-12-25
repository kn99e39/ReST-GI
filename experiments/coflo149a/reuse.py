"""reuse.py scene edits seed out.json [arm ..]: kept Global factors against all factors made again, after single random edits from the start pose, for the rules
of WL149 and WL149A, and both against the explicit composition. An arm is rule:tolerance, the rules:

  bins    that of coflo.transport.kept_factors: Q and P anew everywhere; c and a made again where the token or the bins' directions have changed by more than
          the tolerance, whether the patch has moved or not
  whole   that of WL149: all four factors of a patch together, always on the patches of the moved object
  fresh   whole, but Q and P anew everywhere

For every edit and arm, as in WL149: the share of the patches whose c and a were made again (of all, of the moved, of the standing ones); the distance of S E (the
outgoing Global contribution) and of J (the light that all states send to every address) from the same states with all factors made again ("new"), and of both from
the explicit composition at the same pose.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import *                                             # noqa: E402,F401,F403

KINDS = dict(bins=KeptFactors, whole=WholePatch, fresh=FreshWhole)
scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ARMS = [(a, KINDS[a.split(":")[0]], float(a.split(":")[1])) for a in sys.argv[5:] or ("whole:0.1", "bins:0.1", "bins:inf")]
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


if __name__ == "__main__":
    base = r.geometry()
    start, before = r.b.config(), r.poses()
    result = dict(scene=scene, seed=seed, patches=P, depth=r.depth, edits=[])
    first = {kind: kind(r.gen, r.states).follow(base) for kind in dict.fromkeys(k for _, k, _ in ARMS)}
    for label, name, amount, config in drawn(r, count, seed, start=start):
        r.stand(start)
        report = r.stand(config)
        geometry, s, moved = r.geometry(), r.source(whole=True), r.moved(before)
        E1 = r.C(r.S(s, seen=False)).values
        E = r.learned(geometry, s)
        SE, J = r.S(E, seen=False).values, light(E1, E.values)
        XSE, XJ = explicit(s)
        row = dict(label=label, object=name, amount=amount, links_kept=report["entries_kept"] / report["entries"], moved=float(moved.float().mean()),
                   new=dict(explicit_SE=distance(SE, XSE, OUTGOING), explicit_J=distance(J, XJ, INCIDENT)), kept={})
        for arm, kind, tolerance in ARMS:
            k = copied(first[kind], tolerance=tolerance)
            Ek = k.incident(geometry, s)
            got, again = k.report(), ~torch.isclose(k.token, first[kind].token, rtol=0, atol=0).all(1)
            a, c = r.S(Ek, seen=False).values, light(E1, Ek.values)
            row["kept"][arm] = dict(
                renewed=got["renewed"] / P, moved=float(again[moved].float().mean()) if bool(moved.any()) else 0., standing=float(again[~moved].float().mean()),
                largest_change=got["largest_change"], mean_change=got["mean_change"], SE=distance(a, SE, OUTGOING), J=distance(c, J, INCIDENT),
                explicit_SE=distance(a, XSE, OUTGOING), explicit_J=distance(c, XJ, INCIDENT))
            del a, c, Ek, k
        result["edits"].append(row)
        k = row["kept"]
        print(f"{scene} {label:22s} moved {row['moved']:.3f} | generator against explicit: S E {100 * row['new']['explicit_SE']['flux']:.2f} % | "
              + " | ".join(f"{t}: {100 * v['renewed']:.1f} (of the moved {100 * v['moved']:.0f}) S E {100 * v['SE']['flux']:.3f} J {100 * v['J']['flux']:.4f} worst {100 * v['J']['max']:.1f}" for t, v in k.items()), flush=True)
    finish(out, result)
