"""movie.py generator.pt out.npz [--frames N] [--first K --count M] [--size W H] [--spp N] [--reference N]: images of the Dining Room along the motion of profile_moving.py: the first-hit pipeline
with the trained generator, its parts (camera, state), and path-traced ones of the same frames (--reference samples a pixel, at most seven scattering events; 0: none)."""

import argparse
import time

import dining                                                           # first
import numpy as np
import torch
from coflo.training.global_training import load
from profile_moving import path_of
from reference import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--size", type=int, nargs=2, default=(512, 512))
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--reference", type=int, default=1024)
    ap.add_argument("--tolerance", type=float, default=.1, help="of the kept factors of the Global generator; 0: all are made anew")
    ap.add_argument("--small", type=float, default=None, help="the share of the area whose smallest patches keep the flux alone (FirstHitRenderer, small)")
    a = ap.parse_args()
    model, meta = load(a.generator)
    P, got, t0 = meta["settings"], dict(ours=[], camera=[], traced=[], traced_one=[], v=[]), time.time()
    room = dining.Room(*a.size, P["patch_size"], P["budget"], log=lambda s: None).compile()
    renderer = room.renderer(model, links=P["links"], rays=P["rays"], factors=a.tolerance or 1e-9, small=a.small, reconstructor=None)
    shape = lambda x: x.float().cpu().numpy().reshape(a.size[1], a.size[0], 3).astype(np.float16)
    for k in range(a.first, min(a.first + a.count, a.frames)):
        v = path_of(k, a.frames)
        room.place(v)
        renderer.update()
        n, x, y = max(1, a.spp // 16), 0., 0.
        for j in range(n):
            image, info = renderer.image(min(16, a.spp), 1000 * k + j)
            x, y = x + image / n, y + (info["EMIT"] + info["L1"]) / n
        got["ours"].append(shape(x)), got["camera"].append(shape(y)), got["v"].append(v)
        if a.reference:
            for name, depth in (("traced", 8), ("traced_one", 2)):
                got[name].append(render(room.scene, depth, a.reference, 9000 + 100 * k)[0].astype(np.float16))
        print(f"frame {k}: ours {float(got['ours'][-1].astype(np.float64).mean()):.5f}" + (f", path traced {float(got['traced'][-1].astype(np.float64).mean()):.5f}" if a.reference else "") + f", {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, **{k: np.stack(x) for k, x in got.items() if len(x)})
    dining.end()


if __name__ == "__main__":
    main()
