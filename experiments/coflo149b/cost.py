"""cost.py scene edits seed out.json: what the steps of a state build after an edit cost, each awaited by itself (draft state, 256 x 256, the backend's own builds, factors kept). A step waits
for the device before and after it, so its time holds the host's part and the device's; together they take longer than the build, in which the two overlap. The build without these
waits is timed before. Needs the card alone."""

import json
import os
import sys
import time

import coflo                                                    # noqa: F401  (before the scene)
import numpy as np
import torch

from coflo.physical.cuda_kernel import Kernel
from coflo.transport import coupling_kernel, delta_chains, direct_source, kept_factors, link_coupling, split_states
from coflo.transport.domain_factor import CompiledDomain
from coflo.transport.medium_factor import CompiledMedium
from coflo_playground.backend_coflo import CofloBackend
from coflo_playground.engine import PRESETS, Settings

scene, edits, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.set_grad_enabled(False)
b, S, sync = CofloBackend(scene, 256, readout="first"), Settings(resolution=256, **PRESETS["draft"]), torch.cuda.synchronize
rng = np.random.default_rng([seed, sum(map(ord, scene))])
names = [n for n in b.config() if not n.startswith("light")]


def edit(e):
    name = names[e % len(names)]
    while True:
        trial = {k: dict(v, pos=list(v["pos"])) for k, v in b.config().items()}
        for a in (0, 1):
            trial[name]["pos"][a] += float(rng.uniform(-.1, .1))
        if b.validate(trial)[0]:
            break
    b.apply_scene(trial)
    return name


def build():
    sync()
    t = time.perf_counter()
    b.build(S, 1, 0, lambda: False, lambda s: None)
    sync()
    return 1e3 * (time.perf_counter() - t)


build()
b.trace(16, 1)
for e in range(2 * len(names) + 1):
    edit(e)
    build()
plain = []
for e in range(edits):
    edit(e)
    plain.append(build())

# ---- every step by itself
spent, stack, seen, response = {}, [], {}, [None]


def step(owner, name, label):
    """Times owner.name under ``label`` (a string, or a function of the number of the call in this build), without the steps inside it."""
    f = getattr(owner, name)

    def timed(*a, **kw):
        k = seen[owner, name] = seen.get((owner, name), 0) + 1
        what = label if isinstance(label, str) else label(k)
        if what in ("q", "G", "R"):
            response[0] = what
        if what == ".domain":                                   # the operator of a medium or of glass follows the surfaces' response
            what = response[0] + what
        elif what.startswith("."):                              # a part of the step around it
            what = stack[-1][0] + what
        sync()
        t = time.perf_counter()
        stack.append([what, 0.])
        try:
            return f(*a, **kw)
        finally:
            sync()
            d = time.perf_counter() - t
            inner = stack.pop()[1]
            spent[what] = spent.get(what, 0.) + 1e3 * (d - inner)
            if stack:
                stack[-1][1] += d
    setattr(owner, name, timed)


step(link_coupling.LinkCoupling, "update", "relation")
step(link_coupling.LinkCoupling, "patch_geometry", "geometry")
step(direct_source.DirectSource, "add", "source")
step(split_states.SplitResponse, "respond", lambda k: ("q", "G")[k - 1])
step(coupling_kernel.SplitCoupling, "apply", lambda k: ("C q", "C G")[k - 1])
step(coupling_kernel.SplitCoupling, "_tables", ".tables")
step(kept_factors.KeptFactors, "follow", "tokens and factors")
step(kept_factors.KeptFactors, "incident", "E")
for name, label in (("_allocate", "chains: paths"), ("_pass", "chains: paths"), ("_reconstruct", "chains: maps"), ("_keep", "chains: maps"), ("incident", "chains: c")):
    step(delta_chains.DeltaChains, name, label)
for owner in (CompiledMedium, CompiledDomain):
    step(owner, "__call__", ".domain")
for name in ("respond",):
    step(split_states.SplitReadout, name, "R")
for name in ("expose", "assemble"):
    step(split_states.SplitReadField, name, "R")
launch = Kernel.__call__


def kernel(self, lanes, *a):
    if self.name != "apply":
        return launch(self, lanes, *a)
    sync()
    t = time.perf_counter()
    launch(self, lanes, *a)
    sync()
    d = time.perf_counter() - t
    spent[stack[-1][0] + ".entries"] = spent.get(stack[-1][0] + ".entries", 0.) + 1e3 * d
    stack[-1][1] += d


Kernel.__call__ = kernel
rows = []
for e in range(edits + len(names)):
    name = edit(e)
    spent.clear()
    seen.clear()
    ms = build()
    rows.append(dict(moved=name, ms=ms, steps=dict(spent), rest=ms - sum(spent.values())))
rows = rows[len(names):]

# ---- what the two steps cost that record a kernel in Python at every launch, with next to no work in it
Kernel.__call__, fixed = launch, {}
points, chains, fx, few = b._source_points(), b.chains, b.scene.fx, torch.arange(8, dtype=torch.int32, device="cuda")
kinds = [1]                                                     # rays a point: some patches ask an emitter with several, by a kernel of its own
if not len(fx.spots) and points.rays > 1 and points._kinds(b._kept["states"].split, None if chains is None else chains.patches)[1]:
    kinds.append(points.rays)


def least(f):
    ms = []
    for _ in range(12):
        sync()
        t = time.perf_counter()
        f()
        sync()
        ms.append(1e3 * (time.perf_counter() - t))
    return float(np.median(ms[4:]))


fixed["source"] = least(lambda: [list(points._arriving(fx, 0, few, rays)) for rays in kinds])
if chains is not None:
    first, weight, row = type(chains)._allocate(chains, 1, None)
    fixed["chains: paths"] = least(lambda: chains._pass(row[:256], 0, first, weight, 0))
json.dump(dict(scene=scene, seed=seed, patches=int(b.scene.car.NP), plain_ms=plain, fixed=fixed, rows=rows), open(out, "w"), indent=1)
med = lambda f: float(np.median([f(r) for r in rows]))
print(f"{scene}: a build {np.median(plain):.1f} ms, with every step awaited {med(lambda r: r['ms']):.1f} ms: " + ", ".join(f"{k} {med(lambda r: r['steps'].get(k, 0.)):.2f}" for k in rows[-1]["steps"]) + f", rest {med(lambda r: r['rest']):.2f} | with next to no work: " + ", ".join(f"{k} {v:.2f}" for k, v in fixed.items()))
sys.stdout.flush()
os._exit(0)
