"""apply.py: WL155: the frame of the moving Dining Room with and without the Reconstructor.

    python apply.py quality out.npz out.json name=net.pt ..      frames 0, 16, 32 of 48 with 1, 2 and 4 samples a pixel, eight images each, against --reference (path traced, 8,192 samples)
    python apply.py film out.npz name=net.pt ..                  48 frames of the motion with 1 and with 4 samples a pixel, as they are and by the Reconstructor (8 bits, sRGB)
    python apply.py time out.json name=net.pt ..                 all five groups moving, 80 frames a way, the ways by turns: the whole frame without awaiting anything inside; the Reconstructor by itself

COFLO153_MODEL, COFLO153_REFERENCE as in experiments/coflo152/frame.py, whose settings these are (small=.04, links between clusters, the sky from the points)."""

import json
import os
import sys
import time

import dining                                                           # first (experiments/coflo150)
import numpy as np
import torch
from equal import errors
from frame import N, gathered, made, psnr, to, wait                     # (experiments/coflo152)

from coflo.rendering.reconstructor import Reconstructor

SPPS = 1, 2, 4


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def srgb_psnr(x, y):
    """White at 1, clipped, the sRGB curve (the comparisons with NRC, results/state_numbers)."""
    return float(-10 * np.log10(np.mean((srgb(x) - srgb(y)) ** 2)))


def quality(out, table, nets):
    (room, r), M, rows, pics = made(False), np.load(os.environ["COFLO153_REFERENCE"]), [], {}
    pic = lambda x: x.double().cpu().numpy().reshape(N, N, 3)
    gathered(room, r, 48)
    for i, k in enumerate((0, 16, 32)):
        y = M[f"frame_{i}"].astype(np.float64)
        white = float(np.percentile(y, 97))
        for j in (k - 1, k):
            to(room, j, 48), r.update()
        for spp in SPPS:
            got, shown = {n: [] for n in ("none", *nets)}, {n: [] for n in ("none", *nets)}
            for j in range(8):
                for n in got:                                           # (the same rays)
                    x = pic(r.image(spp, 1000 + 17 * j, reconstructor=nets.get(n))[0])
                    got[n].append(dict(errors(x, y), psnr=srgb_psnr(x, y), psnr97=psnr(x, y, white)))
                    shown[n].append(srgb(x))
                    if not j:
                        pics[f"{n}, {spp}, {k}"] = x.astype(np.float32)
            rows += [dict(frame=k, spp=spp, net=n, **{q: float(np.mean([e[q] for e in v])) for q in v[0]}, first=v[0],
                          flicker=float(255 * np.sqrt(np.var(shown[n], axis=0, ddof=1).mean()))) for n, v in got.items()]             # (from image to image of what does not move, in steps of 8 bits)
    for n in ("none", *nets):
        for spp in SPPS:
            m = {q: np.mean([e[q] for e in rows if e["net"] == n and e["spp"] == spp]) for q in ("psnr", "psnr97", "median", "l2", "blocks", "light", "flicker")}
            print(f"{n:10s} {spp} spp: PSNR {m['psnr']:.2f} (97th percentile {m['psnr97']:.2f}) dB, median {100 * m['median']:.2f}, L2 {100 * m['l2']:.1f}, blocks {100 * m['blocks']:.2f}, light {100 * m['light']:.2f} %, from image to image {m['flicker']:.2f} of 255", flush=True)
    np.savez_compressed(out, **pics)
    json.dump(rows, open(table, "w"), indent=1)


def film(out, nets, frames=48):
    room, r = made(False)
    gathered(room, r, frames)
    pics = {}
    for k in range(frames):
        to(room, k, frames), r.update()
        for spp in (1, 4):
            for n in ("none", *nets):
                pics.setdefault(f"{n}, {spp}", []).append((255 * srgb(r.image(spp, 5000 + k, reconstructor=nets.get(n))[0].cpu().numpy().reshape(N, N, 3)) + .5).astype(np.uint8))
    np.savez_compressed(out, **{k: np.stack(v) for k, v in pics.items()})


def times(out, nets, frames=41):
    (room, r), now, rows = made(False), time.perf_counter, []
    gathered(room, r, frames)
    for spp in SPPS:
        arms = ["none", *nets]
        took = {n: [] for n in arms}
        for k in range(frames):                                         # (a lap that does not count: memory is found for all poses)
            to(room, k, frames), r.update(), r.image(spp, 5, reconstructor=nets.get(arms[k % len(arms)]))
        for k in range(86 * len(arms)):                                 # (41 is prime: every way comes by every pose)
            n = arms[k % len(arms)]
            wait()
            t = now()
            to(room, k, frames), r.update(), r.image(spp, 1000 + k, reconstructor=nets.get(n)), wait()
            took[n].append(1e3 * (now() - t))
        for n in arms:
            net, t_ = nets.get(n), took[n][6:]
            row = dict(spp=spp, net=n, frame=float(np.median(t_)), tenths=[float(np.quantile(t_, q)) for q in (.1, .9)], most=float(np.max(t_)), slow=[(k, x) for k, x in enumerate(took[n]) if x > 1.2 * np.median(t_)], memory_gb=torch.cuda.max_memory_allocated() / 1e9)
            if net is not None:
                cam = r._camera(r._view(spp, 5, reconstructor=net), r.chains)
                base, H, _ = cam.whole(r.state)
                alone = []
                for _ in range(30):
                    wait()
                    t = now()
                    net(base["EMIT"], base["L1"], H, cam.shots, spp, (N, N)), wait()
                    alone.append(1e3 * (now() - t))
                row["alone"] = float(np.median(alone))
            rows.append(row)
            print({k: [round(x, 2) for x in v] if k == "tenths" else round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    nets = {a.split("=")[0]: Reconstructor(a.split("=", 1)[1]) for a in rest if "=" in a}
    quality(*rest[:2], nets) if what == "quality" else dict(film=film, time=times)[what](rest[0], nets)
    dining.end()
