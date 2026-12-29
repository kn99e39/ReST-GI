"""profile_moving.py generator.pt|none out.json [--frames N] [--size W H] [--spp N] [--one] [--tolerance X] [--set key=value ..]: the Dining Room while its parts move. Every frame all
five groups stand somewhere else (--one: only the first one, the ceramics along z); measured are the edit of the scene, the state build and the image, each awaited, and the stages the renderer
tells of. Beside them, on the same frames, Mitsuba's path tracer with the same samples a pixel. Runs first through some frames that do not count.
--tolerance: of the kept factors of the Global generator (0: every factor whose input has changed at all is made anew)."""

import argparse
import json
import math
import time
from pathlib import Path

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from train import DEFAULTS

WARM = 10


def path_of(k, frames):
    """The five numbers of the placement in frame k: every group goes to and fro, each at a pace of its own."""
    t = k / frames
    return [.5 + .5 * math.sin(2 * math.pi * (n * t + p)) for n, p in ((1, 0.), (1, .25), (2, .1), (1, .4), (1, .9))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--size", type=int, nargs=2, default=(512, 512))
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--one", action="store_true", help="only the first group moves")
    ap.add_argument("--tolerance", type=float, default=.1)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)})
    model = None
    if a.generator != "none":
        from coflo.training.global_training import load
        model, meta = load(a.generator)
        P.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
    room = dining.Room(*a.size, P["patch_size"], P["budget"]).compile()
    if model is None:                                                   # the cost does not depend on the weights
        from coflo.transport.generator import GlobalGenerator
        torch.manual_seed(1)
        model = GlobalGenerator().to("cuda").eval()
    renderer = room.renderer(model, links=P["links"], rays=P["rays"], factors=a.tolerance or 1e-9, small=P["small"], reconstructor=None)
    path, told, follow = mi.load_dict(dict(type="path", max_depth=8, rr_depth=100)), {}, renderer.coupling.update

    def update(*more, **how):                                                  # what the relation says of its update
        told["links"] = follow(*more, **how)
        return told["links"]
    renderer.coupling.update = update
    wait, rows = torch.cuda.synchronize, []
    for k in range(-WARM, a.frames):
        v = path_of(k, a.frames)
        if a.one:
            v = [v[0], *path_of(0, a.frames)[1:]]
        wait(); t = [time.perf_counter()]
        room.place(v); wait(); t.append(time.perf_counter())
        stages = renderer.update(); wait(); t.append(time.perf_counter())
        image, info = renderer.image(a.spp, 1000 + max(k, 0)); wait(); t.append(time.perf_counter())
        ms = [1e3 * (y - x) for x, y in zip(t, t[1:])]
        dr.eval(mi.render(room.scene, integrator=path, spp=a.spp, seed=max(k, 0))); dr.sync_thread(); wait()
        traced = 1e3 * (time.perf_counter() - t[-1])
        if k >= 0:
            rows.append(dict(frame=k, v=v, edit=ms[0], build=ms[1], image=ms[2], total=sum(ms), path_traced=traced, links=told["links"][0], stages={n: 1e3 * s for n, s in stages.items()}, camera={n: 1e3 * s for n, s in info["seconds"].items()},
                             renewed=getattr(renderer.factors, "renewed", None)))
    med = lambda f: float(np.median([f(r) for r in rows]))
    split = renderer.states.split
    d = dict(generator=a.generator, size=list(a.size), spp=a.spp, frames=a.frames, patches=int(room.carrier.NP), entries=len(renderer.coupling.rel.row), flat=len(split.flat_patches), lobed=len(split.lobed_patches),
             parts=[(len(p), p.op.numbers) for p in split.parts], chains=None if renderer.chains is None else len(renderer.chains.patches), settings=P, median={k: med(lambda r: r[k]) for k in ("edit", "build", "image", "total", "path_traced")}, renewed=med(lambda r: r["renewed"] if r["renewed"] is not None else -1), tolerance=a.tolerance, moving="one group" if a.one else "all five groups",
             slowest=max(r["total"] for r in rows), stages={k: med(lambda r: r["stages"].get(k, 0.)) for k in rows[-1]["stages"]}, camera={k: med(lambda r: r["camera"].get(k, 0.)) for k in rows[-1]["camera"]},
             memory_gb=torch.cuda.max_memory_reserved() / 1e9, rows=rows)
    Path(a.out).write_text(json.dumps(d, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in d.items() if k != "rows"}, indent=1))
    dining.end()


if __name__ == "__main__":
    main()
