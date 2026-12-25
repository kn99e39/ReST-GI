"""sequence.py scene steps seed out.json: kept Global factors over long sequences of edits, against all factors made again at every pose, for the rule of
coflo.transport.kept_factors ("bins") and that of WL149 ("whole") on the same edits. The sequences are those of experiments/coflo149/sequence.py:

walk    ``steps`` random edits, each from the pose that the one before it left (moves of 2 to 15 cm, turns of 5 to 30 degrees, lamps too), then back to the start pose
slide   one object moved 2 cm further in one direction, ``steps`` times or as far as it can go, then back to the start pose
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import *                                             # noqa: E402,F401,F403

scene, steps, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = Room(scene)
P, sp = int(r.car.NP), r.split
own = lambda v, nodes=INCIDENT: SplitField(sp, *nodes, values=v)
start = r.b.config()


def slide():
    best = []
    for name in (n for n in start if not n.startswith("light")):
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


def flux(a, b, nodes):
    A, B = r.per_patch(a, nodes), r.per_patch(b, nodes)
    return float((A - B).abs().sum() / B.sum())


if __name__ == "__main__":
    result = dict(scene=scene, seed=seed, patches=P, sequences={})
    for what, edits_ in (("walk", drawn(r, steps, seed, start=start, moves=(.02, .15), turns=(5, 30), chained=True)), ("slide", slide())):
        r.stand(start)
        rules = {n: kind(r.gen, r.states).follow(r.geometry()) for n, kind in (("bins", KeptFactors), ("whole", WholePatch))}
        rows = []
        for label, name, amount, config in [*edits_, ("back to the start", "", 0., start)]:
            r.stand(config)
            geometry, s = r.geometry(), r.source(whole=True)
            E1 = r.C(r.S(s, seen=False)).values
            light = lambda E: E1 + r.C(r.S(own(E1 + E), seen=False)).values
            new = r.learned(geometry, s)
            SE, J = r.S(new, seen=False).values, light(new.values)
            row = dict(label=label)
            for n, k in rules.items():
                E = k.incident(geometry, s)
                got = k.report()
                row[n] = dict(renewed=got["renewed"] / P, largest_change=got["largest_change"], SE=flux(r.S(E, seen=False).values, SE, OUTGOING), J=flux(light(E.values), J, INCIDENT))
                del E
            rows.append(row)
            print(f"{scene} {what} {len(rows):2d} {label:22s} " + " | ".join(f"{n}: again {100 * row[n]['renewed']:.1f} S E {100 * row[n]['SE']:.3f} J {100 * row[n]['J']:.4f}" for n in rules), flush=True)
        result["sequences"][what] = rows
    finish(out, result)
