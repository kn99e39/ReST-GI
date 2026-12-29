"""default.py: WL155A: the moving Dining Room as the renderer draws it by default, now through the Reconstructor that is kept for the scene, beside the same images as they are.

    python default.py quality default|options out.npz out.json     frames 0, 16, 32 of 48, 1 to 64 samples a pixel, one image each, against COFLO153_REFERENCE (path traced, 8,192 samples)
    python default.py time default|options out.json                all five groups moving, 80 frames a way, the ways by turns: the whole frame without awaiting anything inside

default: nothing is asked of the renderer but the links and rays that its generator was trained with. options: with clusters and sky="points" (worklog 152). full: as default,
with every direction (price=None). Until worklog 156A the default was full, and options had small=.04; until worklog 151A the default had no maps of the sky, until 154B no links from clusters: it is what options asks for since.
COFLO153_MODEL as in experiments/coflo152/frame.py. COFLO155A_NET: a network's file in place of the one that is kept for the scene."""

import json
import os
import sys
import time

import dining                                                           # first (experiments/coflo150)
import numpy as np
import torch
from apply import srgb_psnr                                             # (experiments/coflo155)
from equal import errors                                                # (experiments/coflo150b)
from frame import N, to, wait                                           # (experiments/coflo152)
from profile_moving import path_of

from coflo.training.global_training import load

WAYS = dict(default={}, options=dict(sky=dict(suns=4, first=8), clusters=True), full=dict(price=None))
SPPS, ARMS = (1, 2, 4), dict(as_it_is=None, by_default=True)


def made(way):
    model, meta = load(os.environ["COFLO153_MODEL"])
    P = meta["settings"]
    room = dining.Room(N, N, P["patch_size"], P["budget"], log=lambda s: None).compile()
    room.place(path_of(0, 48))
    own = dict(reconstructor=os.environ["COFLO155A_NET"]) if "COFLO155A_NET" in os.environ else {}
    r = room.renderer(model, links=P["links"], rays=P["rays"], **WAYS[way], **own)
    if r.reconstructor is None:
        raise SystemExit("no Reconstructor: " + r.unreconstructed)
    k = 0
    while k < 8 or getattr(r.points, "standing", None) is not None and r.points.standing.count < r.points.standing.passes:                 # (until the light past the standing shapes is gathered)
        to(room, k, 48), r.update(), r.image(1, 5)
        k += 1
    return room, r


def quality(way, out, table):
    (room, r), M, rows, pics = made(way), np.load(os.environ["COFLO153_REFERENCE"]), [], {}
    for i, k in enumerate((0, 16, 32)):
        y = M[f"frame_{i}"].astype(np.float64)
        for j in (k - 1, k):
            torch.cuda.empty_cache()                                    # (a state of the default settings takes 9.5 GB while it is made, of the 12 that a run may have: what the images of 64 samples left goes first)
            to(room, j, 48), r.update()
        for spp in (*SPPS, 8, 16, 64):
            for arm, how in ARMS.items():
                x, parts = r.image(spp, 1000, reconstructor=how)
                assert parts["reconstructed"] == bool(how)
                x = x.cpu().numpy().reshape(N, N, 3)
                rows.append(dict(frame=k, spp=spp, arm=arm, psnr=srgb_psnr(x, y), **errors(x, y)))
                if spp in SPPS:
                    pics[f"{arm}, {spp}, {k}"] = x.astype(np.float32)
    for spp in (*SPPS, 8, 16, 64):
        m = {a: {q: np.mean([e[q] for e in rows if e["arm"] == a and e["spp"] == spp]) for q in ("psnr", "median", "blocks", "light")} for a in ARMS}
        print(f"{way} {spp:3d} spp: " + "; ".join(f"{a} {v['psnr']:.2f} dB, median {100 * v['median']:.2f}, blocks {100 * v['blocks']:.2f}, light {100 * v['light']:.2f} %" for a, v in m.items()), flush=True)
    np.savez_compressed(out, **pics)
    json.dump(rows, open(table, "w"), indent=1)


def times(way, out, frames=41):
    (room, r), now, rows = made(way), time.perf_counter, []
    for spp in SPPS:
        took = {a: [] for a in ARMS}
        torch.cuda.empty_cache()
        for k in range(frames):                                         # (a lap that does not count: memory is found for all poses)
            to(room, k, frames), r.update(), r.image(spp, 5, reconstructor=[None, True][k % 2])
        for k in range(86 * 2):                                         # (41 is odd: every way comes by every pose)
            arm = ("as_it_is", "by_default")[k % 2]
            wait()
            t = now()
            to(room, k, frames), r.update(), r.image(spp, 1000 + k, **({} if ARMS[arm] else dict(reconstructor=None))), wait()
            took[arm].append(1e3 * (now() - t))
        for arm, t in took.items():
            rows.append(dict(spp=spp, arm=arm, frame=float(np.median(t[6:])), tenths=[float(np.quantile(t[6:], q)) for q in (.1, .9)], most=float(np.max(t[6:])), memory_gb=torch.cuda.max_memory_allocated() / 1e9))
            print(way, {k: [round(x, 2) for x in v] if k == "tenths" else round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    dict(quality=quality, time=times)[sys.argv[1]](*sys.argv[2:])
    dining.end()
