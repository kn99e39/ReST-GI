"""frames.py generator.pt out.json [--frames N] [--size W H] [--spp N] [--one] [--tolerance X] [--set key=value ..]: the frame of the moving Dining Room as a caller gets it: the measurement of
experiments/coflo150/profile_moving.py (same room, placements, renderer, stages and output) but that an edit leaves Mitsuba's scene behind where the renderer needs nothing of it
(FirstHitRenderer.on_kernels), and that Mitsuba's path tracer renders the same frames afterwards, in a loop of its own, on its scene brought to their poses."""
import argparse
import json
import time
from pathlib import Path

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from profile_moving import WARM, path_of
from train import DEFAULTS

from coflo.training.global_training import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--size", type=int, nargs=2, default=(512, 512))
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--one", action="store_true", help="only the first group moves")
    ap.add_argument("--tolerance", type=float, default=.1)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)})
    model, meta = load(a.generator)
    P.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
    room = dining.Room(*a.size, P["patch_size"], P["budget"], log=lambda s: None).compile()
    renderer = room.renderer(model, links=P["links"], rays=P["rays"], factors=a.tolerance or 1e-9, small=P["small"], reconstructor=None)
    told, follow, wait, rows = {}, renderer.coupling.update, torch.cuda.synchronize, []

    def update(*more, **how):                                                  # what the relation says of its update
        told["links"] = follow(*more, **how)
        return told["links"]
    renderer.coupling.update = update

    def placement(k):
        v = path_of(k, a.frames)
        return [v[0], *path_of(0, a.frames)[1:]] if a.one else v
    for k in range(-WARM, a.frames):
        v = placement(k)
        wait(); t = [time.perf_counter()]
        room.adapter.place(room.carrier, dining.placement(v), mitsuba=not renderer.on_kernels); wait(); t.append(time.perf_counter())
        stages = renderer.update(); wait(); t.append(time.perf_counter())
        image, info = renderer.image(a.spp, 1000 + max(k, 0)); wait(); t.append(time.perf_counter())
        ms = [1e3 * (y - x) for x, y in zip(t, t[1:])]
        if k >= 0:
            rows.append(dict(frame=k, v=v, edit=ms[0], build=ms[1], image=ms[2], total=sum(ms), links=told["links"][0], stages={n: 1e3 * s for n, s in stages.items()},
                             camera={n: 1e3 * s for n, s in info["seconds"].items()}, renewed=getattr(renderer.factors, "renewed", None), light=float(image.mean())))
    memory, path = torch.cuda.max_memory_reserved() / 1e9, mi.load_dict(dict(type="path", max_depth=8, rr_depth=100))
    for k in range(-WARM, a.frames):
        room.adapter.place(room.carrier, dining.placement(placement(k))); dr.sync_thread(); wait(); t = time.perf_counter()
        dr.eval(mi.render(room.scene, integrator=path, spp=a.spp, seed=max(k, 0))); dr.sync_thread(); wait()
        if k >= 0:
            rows[k]["path_traced"] = 1e3 * (time.perf_counter() - t)
    med = lambda f: float(np.median([f(r) for r in rows]))
    split = renderer.states.split
    d = dict(generator=a.generator, size=list(a.size), spp=a.spp, frames=a.frames, patches=int(room.carrier.NP), entries=len(renderer.coupling.rel.row), flat=len(split.flat_patches), lobed=len(split.lobed_patches),
             parts=[(len(p), p.op.numbers) for p in split.parts], chains=None if renderer.chains is None else len(renderer.chains.patches), settings=P, on_kernels=renderer.on_kernels, untraced=renderer.untraced,
             median={k: med(lambda r: r[k]) for k in ("edit", "build", "image", "total", "path_traced")}, renewed=med(lambda r: r["renewed"] or 0), quartiles=[float(q) for q in np.percentile([r["total"] for r in rows], (25, 75))],
             slowest=max(r["total"] for r in rows), stages={k: med(lambda r: r["stages"].get(k, 0.)) for k in rows[-1]["stages"]}, camera={k: med(lambda r: r["camera"].get(k, 0.)) for k in rows[-1]["camera"]},
             memory_gb=memory, rows=rows)
    Path(a.out).write_text(json.dumps(d, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in d.items() if k != "rows"}, indent=1))
    dining.end()


if __name__ == "__main__":
    main()
