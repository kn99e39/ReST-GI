"""sequence.py scene steps seed out.json: kept Global factors over long sequences of edits, against all factors made again at every pose.

walk    ``steps`` random edits, each from the pose that the one before it left (moves of 2 to 15 cm, turns of 5 to 30 degrees, lamps too), then back to the start pose
slide   one object moved 2 cm further in one direction, ``steps`` times or as far as it can go, then back to the start pose

Two rules decide which factors are made again: that of coflo.transport.kept_factors, which compares a patch's token with the one its factors were made from
("making"), and, for comparison, the same rule against the token of the build before ("last build"), which does not see small changes that add up.
"""

import sys

from lib149 import *                                            # noqa: F401,F403

from coflo.transport.kept_factors import KeptFactors

scene, steps, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = Room(scene)
P, sp = int(r.car.NP), r.split
own = lambda v, nodes=INCIDENT: SplitField(sp, *nodes, values=v)
start = r.b.config()


def slide():
    names = [n for n in start if not n.startswith("light")]
    best = []
    for name in names:
        for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
            way = []
            for k in range(1, steps + 1):
                trial = {n: dict(v, pos=list(v["pos"])) for n, v in start.items()}
                trial[name]["pos"][axis] += sign * .02 * k
                if not r.b.validate(trial)[0]:
                    break
                way.append((f"{name} {'xy'[axis]}{sign * 2 * k:+d} cm", name, .02 * k, trial))
            if len(way) > len(best):
                best = way
    return best


def distance(a, b, nodes):
    A, B, D = r.per_patch(a, nodes), r.per_patch(b, nodes), r.per_patch(a - b, nodes)
    return dict(flux=float((A - B).abs().sum() / B.sum()), address=float(D.sum() / B.sum()))


result = dict(scene=scene, seed=seed, patches=P, sequences={})
geometry0 = r.geometry()
token0 = r.net.tokens(geometry0)
for what, edits_ in (("walk", drawn(r, steps, seed, start=start, moves=(.02, .15), turns=(5, 30), chained=True)), ("slide", slide())):
    r.stand(start)
    rules = {n: KeptFactors(r.gen, r.states).follow(r.geometry()) for n in ("making", "last build")}
    rows = []
    for label, name, amount, config in [*edits_, ("back to the start", "", 0., start)]:
        r.stand(config)
        geometry, s = r.geometry(), r.source(whole=True)
        E1 = r.C(r.S(s, seen=False)).values
        light = lambda E: E1 + r.C(r.S(own(E1 + E), seen=False)).values
        new = r.learned(geometry, s)
        SE, J, token = r.S(new, seen=False).values, light(new.values), r.net.tokens(geometry)
        row = dict(label=label)
        for n, k in rules.items():
            E = k.incident(geometry, s)
            got = k.report()
            if n == "last build":                               # the tokens that the next build compares with are those of this one, whatever was made again
                far = torch.linalg.vector_norm(token - k.token, dim=1) / torch.linalg.vector_norm(k.token, dim=1)
                k.true = far if not hasattr(k, "true") else k.true
                k.made = token.clone() if not hasattr(k, "made") else k.made
                k.token = token.clone()
            row[n] = dict(renewed=got["renewed"] / P, largest_change=got["largest_change"], mean_change=got["mean_change"],
                          SE=distance(r.S(E, seen=False).values, SE, OUTGOING), J=distance(light(E.values), J, INCIDENT))
            del E
        rows.append(row)
        a, b = row["making"], row["last build"]
        print(f"{scene} {what} {len(rows):2d} {label:22s} making: renewed {a['renewed']:.3f} largest change {a['largest_change']:.3f} S E {a['SE']['flux']:.4f} J {a['J']['flux']:.5f} | "
              f"last build: renewed {b['renewed']:.3f} S E {b['SE']['flux']:.4f} J {b['J']['flux']:.5f}", flush=True)
    result["sequences"][what] = rows
result["token_back_at_the_start"] = float((torch.linalg.vector_norm(r.net.tokens(r.geometry()) - token0, dim=1) / torch.linalg.vector_norm(token0, dim=1)).max())
finish(out, result)
