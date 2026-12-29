"""equal_time.py generator.pt out.json [small]: at three frames of the motion of the Dining Room, the time and the error of one frame of the first-hit pipeline (edit, state build and image, 1 to 16 samples a pixel) and of
Mitsuba's path tracer (edit of its scene and rendering, 1 to 64 samples), 512 x 512, against 8,192 path-traced samples (errors as in experiments/coflo150/equal.py). Times are medians of ten awaited repetitions a frame
between placements that differ in all five groups; errors are of one image."""
import json
import sys
import time

import dining                                                           # first
import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from equal import errors
from profile_moving import path_of
from reference import render

from coflo.training.global_training import load

REPEAT, OURS, TRACED = 10, (1, 4, 16), (1, 4, 8, 16, 24, 32, 48, 64)


def main():
    model, meta = load(sys.argv[1])
    P, wait, out = meta["settings"], torch.cuda.synchronize, []
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    R = room.renderer(model, links=P["links"], rays=P["rays"], small=float(sys.argv[3]) if len(sys.argv) > 3 else None, reconstructor=None)
    path, ours, traced = mi.load_dict(dict(type="path", max_depth=8, rr_depth=100)), {s: [] for s in OURS}, {s: [] for s in TRACED}
    turns = [path_of(k, 48) for k in range(REPEAT + 4)]
    for spp in OURS:                                                    # the first few of every setting do not count
        for k, v in enumerate(turns):
            wait(); t = time.perf_counter()
            room.adapter.place(room.carrier, dining.placement(v), mitsuba=not R.on_kernels); R.update(); R.image(spp, k); wait()
            ours[spp].append(1e3 * (time.perf_counter() - t))
    for spp in TRACED:
        for k, v in enumerate(turns):
            wait(); t = time.perf_counter()
            room.adapter.place(room.carrier, dining.placement(v)); dr.eval(mi.render(room.scene, integrator=path, spp=spp, seed=k)); dr.sync_thread(); wait()
            traced[spp].append(1e3 * (time.perf_counter() - t))
    ms = lambda d: {s: float(np.median(v[-REPEAT:])) for s, v in d.items()}
    for k in (0, 16, 32):
        room.place(path_of(k, 48)); R.update()
        y = render(room.scene, 8, 8192, 77000 + k * 1000)[0].astype(np.float64)
        out.append(dict(frame=k, ours={s: errors(R.image(s, 500)[0].cpu().numpy().reshape(512, 512, 3), y) for s in OURS},
                        traced={s: errors(render(room.scene, 8, s, 31000 + s, each=min(s, 64))[0].astype(np.float64), y) for s in TRACED}))
    d = dict(on_kernels=R.on_kernels, small=sys.argv[3] if len(sys.argv) > 3 else None, ms=dict(ours=ms(ours), traced=ms(traced)), rows=out)
    json.dump(d, open(sys.argv[2], "w"), indent=1)
    for who in ("ours", "traced"):
        for s in out[0][who]:
            print(f"{who:7s}{s:4d} samples {d['ms'][who][s]:7.1f} ms   " + "  ".join(f"{q} {100 * float(np.mean([r[who][s][q] for r in out])):6.2f} %" for q in ("median", "l2", "blocks")), flush=True)
    dining.end()


if __name__ == "__main__":
    main()
