"""frames.py generator.pt out.json [small]: the time of a frame of the moving Dining Room at one sample a pixel (512 x 512, all five groups move, every stage awaited at its end only), with the sky's direct light by the
camera's light sample and from the points of the source state (coflo.rendering.first_hit, ``sky``), pass about pass on one renderer. Two passes of 40 frames each way; the first few frames of a pass do not count.
Before them the frames in which the light past the standing shapes is gathered (coflo.transport.standing_light), from the first one of the motion on."""
import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
from profile_moving import path_of

from coflo.training.global_training import load

FRAMES, WARM, PASSES, SKY = 40, 6, 2, dict(suns=4)


def main():
    model, meta = load(sys.argv[1])
    P, wait, small = meta["settings"], torch.cuda.synchronize, float(sys.argv[3]) if len(sys.argv) > 3 else None
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    r = room.renderer(model, links=P["links"], rays=P["rays"], small=small, sky=SKY, reconstructor=None)
    maps, kept, rows, begin = r.points.sky, r.points.standing, dict(camera=[], points=[]), []
    while kept.count < kept.passes:
        room.adapter.place(room.carrier, dining.placement(path_of(len(begin), FRAMES)), mitsuba=False); wait(); t = time.perf_counter()
        stages = r.update(); wait()
        begin.append(dict(build=1e3 * (time.perf_counter() - t), source=1e3 * stages["source"], passes=kept.count))
    for _ in range(PASSES):
        for way in rows:
            r.points.sky, r.points.standing = (maps, kept) if way == "points" else (None, None)
            for k in range(-WARM, FRAMES):
                wait(); t = [time.perf_counter()]
                room.adapter.place(room.carrier, dining.placement(path_of(k, FRAMES)), mitsuba=False); wait(); t.append(time.perf_counter())
                stages = r.update(); wait(); t.append(time.perf_counter())
                r.image(1, 1000 + max(k, 0)); wait(); t.append(time.perf_counter())
                if k >= 0:
                    rows[way].append(dict(edit=1e3 * (t[1] - t[0]), build=1e3 * (t[2] - t[1]), image=1e3 * (t[3] - t[2]), total=1e3 * (t[3] - t[0]), **{n: 1e3 * s for n, s in stages.items()}))
    out = dict(small=small, sky=SKY, frames=FRAMES * PASSES, patches=int(room.carrier.NP), on_kernels=bool(r.on_kernels), maps_mb=maps.nbytes() / 1e6, kept_mb=kept.nbytes() / 1e6, stand=int(kept.stands.sum()), passes=kept.count, gathering=begin, memory_gb=torch.cuda.max_memory_reserved() / 1e9,
               ways={way: dict(median={n: float(np.median([x[n] for x in v])) for n in v[0]}, slowest=max(x["total"] for x in v), passes=[float(np.median([x["total"] for x in v[i::PASSES]])) for i in range(1)])
                     for way, v in rows.items()})
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    for way, v in out["ways"].items():
        print(way, {n: round(x, 2) for n, x in v["median"].items()}, "slowest", round(v["slowest"], 1), flush=True)
    print("gathering: first builds", [{n: round(x, 1) for n, x in b.items()} for b in begin[:3]], "then", {n: round(float(np.median([b[n] for b in begin[2:]])), 2) for n in ("build", "source")}, "for", len(begin) - 2, "builds")
    print(dining.bound())
    dining.end()


if __name__ == "__main__":
    main()
