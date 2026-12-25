"""exact.py scene out.json: the kept Global factors where the link relation has not changed. A build, then a further one at the same pose with the source of another
round, and one after an edit of a lamp that hides nothing where the room has such a lamp: patches made again, bits of the factors, E against the full regeneration."""

import sys

from lib149 import *                                            # noqa: F401,F403

from coflo.transport.kept_factors import KeptFactors

scene, out = sys.argv[1:3]
r = Room(scene)
kept = KeptFactors(r.gen, r.states)
result = dict(scene=scene, patches=int(r.car.NP), builds=[])


def step(what, s):
    geometry = r.geometry()
    first = kept.geometry is None
    before = None if first else [v.clone() for v in (kept.c, kept.Q, kept.receive, kept.flat, kept.full)]
    E = kept.incident(geometry, s)
    new = r.learned(geometry, s)
    row = dict(what=what, renewed=kept.renewed, same_bits=None if first else all(torch.equal(a, b) for a, b in zip(before, (kept.c, kept.Q, kept.receive, kept.flat, kept.full))),
               E=float((E.values - new.values).norm() / new.values.norm()))
    result["builds"].append(row)
    print(scene, row, flush=True)


step("first build", r.source())
s = r.states.incident(moments=True)
step("another round of the source", r.b._source_points().add(r.fx, s, 1, r.chain.rows))
start = r.b.config()
for name in (n for n in start if n.startswith("light")):
    trial = {k: dict(v, pos=list(v["pos"])) for k, v in start.items()}
    trial[name]["pos"][0] += .1
    if not r.b.validate(trial)[0]:
        trial[name]["pos"][0] -= .2
    report = r.stand(trial)
    if report["entries_kept"] == report["entries"]:             # else the lamp is a body that hides: an edit like any other
        step(f"{name} moved by 10 cm", r.source())
    r.stand(start)
finish(out, result)
