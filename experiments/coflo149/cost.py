"""cost.py scene factors edits seed out.json: canonical state builds after rigid edits, timed whole (draft state, 256 x 256), with the generator's factors kept
("kept") or all made again ("new"). A build at the start pose, one without an edit, then ``edits`` moves of the scene's objects in turn with a camera frame of
16 samples after each, as in the viewer. The moves come from ``seed`` alone, so runs of the two arms with one seed do the same edits. Needs the card alone."""

import json
import os
import sys
import time

import coflo                                                    # noqa: F401  (before the scene)
import numpy as np
import torch

from coflo_playground.backend_coflo import CofloBackend
from coflo_playground.engine import PRESETS, Settings

scene, factors, edits, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng, sync, rows = np.random.default_rng([seed, sum(map(ord, scene))]), torch.cuda.synchronize, []
b = CofloBackend(scene, 256, readout="first", factors=factors)
settings = Settings(resolution=256, **PRESETS["draft"])


def build(number, what, **more):
    sync()
    t0 = time.perf_counter()
    t = b.build(settings, number, 0, lambda: False, lambda s: None)
    sync()
    ms = 1e3 * (time.perf_counter() - t0)
    kept = (b._kept or {}).get("factors")
    rows.append(dict(what=what, ms=ms, stages={k: v for k, v in t.items() if isinstance(v, (int, float))}, entries=len(b.link.rel.row),
                     factors=None if kept is None else kept.report(), **more))
    s, _ = b.trace(16, number)
    b.shade(s)
    sync()


build(100, "first")
build(101, "no edit")
build(102, "no edit")
names = [n for n in b.config() if not n.startswith("light")]
for e in range(edits):
    name = names[e % len(names)]
    while True:
        move = rng.uniform(-.1, .1, 2)
        trial = {k: dict(v, pos=list(v["pos"])) for k, v in b.config().items()}
        for a in (0, 1):
            trial[name]["pos"][a] += float(move[a])
        if b.validate(trial)[0]:
            break
    b.apply_scene(trial)
    build(103 + e, "edit", moved=name, move=[float(m) for m in move])
json.dump(dict(scene=scene, arm=factors, seed=seed, patches=int(b.scene.car.NP), rows=rows), open(out, "w"), indent=1)
ms = np.array([r["ms"] for r in rows if r["what"] == "edit"])
print(f"{scene} {factors}: after an edit median {np.median(ms):.1f} ms (quartiles {np.percentile(ms, 25):.1f} to {np.percentile(ms, 75):.1f}), no edit {rows[2]['ms']:.1f} ms")
sys.stdout.flush()
os._exit(0)
