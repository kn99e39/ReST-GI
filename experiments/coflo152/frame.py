"""frame.py: WL152: the frame of the moving Dining Room (links between clusters, the sky from the points) on the code that is on the path: run it on the commit before the batch and on the one after.

    python frame.py quality out.npz out.json [exact]    frames 0, 16, 32 of 48 against --reference: without noise (4 x 4 sub-pixels with 16 samples each, the camera's pixel filter and the reference's, as
                                                        worklog 154), and with 1 and 4 samples a pixel (eight images each): the errors of worklog 154 and the PSNR
    python frame.py time out.json [exact]               40 frames, all five groups moving, with 1 and 4 samples a pixel: the stages, each awaited, and the frame without awaiting anything inside

exact: every patch as its response says; without it a patch holds the directions that are worth it (price; until worklog 156A the smallest patches kept their flux alone, small=.04).
COFLO153_MODEL: the trained generator (WL150); COFLO153_REFERENCE: npz with frame_0, frame_1, frame_2 (frames 0, 16, 32, path traced). It runs with experiments/coflo150, coflo150a and coflo154 on its path."""

import copy
import json
import os
import sys
import time

import dining                                                           # first (experiments/coflo150)
import numpy as np
import torch
from clusters import FINE, tent                                         # (experiments/coflo154)
from equal import errors
from profile_moving import path_of

from coflo.training.global_training import load
from coflo.transport.split_states import PRICE

N, wait = 512, torch.cuda.synchronize


def made(exact):
    model, meta = load(os.environ["COFLO153_MODEL"])
    P = meta["settings"]
    room = dining.Room(N, N, P["patch_size"], P["budget"], log=lambda s: None).compile()
    room.place(path_of(0, 48))
    r = room.renderer(model, links=P["links"], rays=P["rays"], price=None if exact else PRICE, sky=dict(suns=4, first=8), clusters=True, reconstructor=None)
    r.update()
    return room, r


def to(room, k, frames):
    room.adapter.place(room.carrier, dining.placement(path_of(k, frames)), mitsuba=False)


def gathered(room, r, frames):
    k = 0
    while k < 8 or r.points.standing.count < r.points.standing.passes:  # (until the light past the standing shapes is gathered)
        to(room, k, frames), r.update(), r.image(1, 5)
        k += 1


def psnr(x, y, white):
    """Of images shown with this white, clipped, gamma 2.2; over all pixels and colours."""
    shown = lambda z: np.clip(z / white, 0, 1) ** (1 / 2.2)
    return float(-10 * np.log10(np.mean((shown(x) - shown(y)) ** 2)))


def quality(out, table, exact):
    (room, r), M, rows, pics = made(exact), np.load(os.environ["COFLO153_REFERENCE"]), [], {}
    fine = copy.copy(room.adapter)
    fine.resolution = (N * FINE, N * FINE)                              # (the same sensor)
    pic, plain = lambda x, n=N: x.double().cpu().numpy().reshape(n, n, 3), lambda x: x.reshape(N, FINE, N, FINE, 3).mean((1, 3))
    gathered(room, r, 48)
    for i, k in enumerate((0, 16, 32)):
        y = M[f"frame_{i}"].astype(np.float64)
        for j in (k - 1, k):
            to(room, j, 48), r.update()
        x = 0
        for j in range(16):
            x = x + r.image(1, 100 + j, adapter=fine)[0] / 16
        x, white = pic(x, N * FINE), float(np.percentile(y, 97))
        row = dict(frame=k, box=errors(plain(x), y), tent=errors(tent(x), y), psnr={"box": psnr(plain(x), y, white), "tent": psnr(tent(x), y, white)}, samples={})
        pics[f"{k}, box"], pics[f"{k}, tent"] = plain(x).astype(np.float32), tent(x).astype(np.float32)
        for spp in (1, 4):
            got = [pic(r.image(spp, 1000 + 17 * j)[0]) for j in range(8)]
            e = [dict(errors(z, y), psnr97=psnr(z, y, white), psnr1=psnr(z, y, 1.)) for z in got]
            row["samples"][spp] = {n: float(np.mean([v[n] for v in e])) for n in e[0]}
            pics[f"{k}, {spp} samples"] = got[0].astype(np.float32)
        rows.append(row)
        print({n: round(100 * row["tent"][n], 2) for n in ("median", "blocks", "l2", "light")}, {s: {n: round(v, 3) for n, v in e.items()} for s, e in row["samples"].items()}, flush=True)
    np.savez_compressed(out, **pics)
    json.dump(rows, open(table, "w"), indent=1)


def times(out, exact, frames=40):
    (room, r), now, rows = made(exact), time.perf_counter, {}
    gathered(room, r, frames)
    for spp in (1, 4):
        got, free = [], []
        for k in range(frames):
            wait()
            t = [now()]
            to(room, k, frames), wait(), t.append(now())
            s = r.update()
            wait(), t.append(now()), r.image(spp, 1000 + k), wait(), t.append(now())
            got.append(dict(edit=1e3 * (t[1] - t[0]), image=1e3 * (t[3] - t[2]), total=1e3 * (t[3] - t[0]), **{n: 1e3 * x for n, x in s.items()}))
        for k in range(2 * frames):
            wait()
            t = now()
            to(room, k, frames), r.update(), r.image(spp, 1000 + k), wait()
            free.append(1e3 * (now() - t))
        rows[spp] = dict(median={n: float(np.median([x[n] for x in got])) for n in got[0]}, not_awaited=float(np.median(free)), tenths=[float(np.quantile(free, q)) for q in (.1, .9)], most=float(np.max(free)),
                         memory_gb=torch.cuda.max_memory_allocated() / 1e9)
        print(spp, {n: round(v, 2) for n, v in rows[spp]["median"].items()}, "not awaited", round(rows[spp]["not_awaited"], 2), [round(v, 2) for v in rows[spp]["tenths"]], round(rows[spp]["most"], 2), flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    what, exact = sys.argv[1], sys.argv[-1] == "exact"
    quality(*sys.argv[2:4], exact) if what == "quality" else times(sys.argv[2], exact)
    dining.end()
