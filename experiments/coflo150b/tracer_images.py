"""tracer_images.py render generator.pt out.npz [--way kernels|mitsuba] [--small 0.04] [--frames N] [--first K] [--count M] [--spp N] [--seed S] [--samples S]
tracer_images.py picture kernels.npz mitsuba.npz traced.npz out.png [--at 0 16 32]

render: the images of the moving Dining Room as experiments/coflo150/movie.py makes them (the same frames, seeds and keys, so that experiments/coflo150a/against_movie.py compares them), with
the rays of the frame traced by this package's kernels while Mitsuba's scene is left behind (way kernels), or by Mitsuba (way mitsuba). --seed: of the renderer (the points on the emitters, the
chains); --samples: of the camera's samples. Two draws of one way tell what two draws of different ways may differ by.
picture: three frames side by side: the kernels' image, the one through Mitsuba, the path-traced one; and below them their differences, in blocks of 8 x 8 pixels, on one scale."""
import argparse
import time

import numpy as np


def render(a):
    import dining                                                       # first
    import torch
    from coflo.training.global_training import load
    from profile_moving import path_of
    model, meta = load(a.generator)
    P, got, t0 = meta["settings"], dict(ours=[], camera=[], v=[]), time.time()
    room = dining.Room(*a.size, P["patch_size"], P["budget"], log=lambda s: None).compile()
    R = room.renderer(model, links=P["links"], rays=P["rays"], factors=.1, small=a.small, seed=a.seed, tracer=a.way, reconstructor=None)
    assert R.on_kernels == (a.way == "kernels"), R.untraced
    shape = lambda x: x.float().cpu().numpy().reshape(a.size[1], a.size[0], 3).astype(np.float16)
    for k in range(a.first, min(a.first + a.count, a.frames)):
        v = path_of(k, a.frames)
        room.adapter.place(room.carrier, dining.placement(v), mitsuba=a.way == "mitsuba")
        R.update()
        n, x, y = max(1, a.spp // 16), 0., 0.
        for j in range(n):
            image, info = R.image(min(16, a.spp), 1000 * k + j + 500000 * a.samples)
            x, y = x + image / n, y + (info["EMIT"] + info["L1"]) / n
        got["ours"].append(shape(x)), got["camera"].append(shape(y)), got["v"].append(v)
    assert room.adapter.behind == (a.way == "kernels")
    np.savez(a.out, **{k: np.stack(x) for k, x in got.items()})
    print(f"{len(got['v'])} frames in {time.time() - t0:.0f} s, mean light {np.mean([x.astype(np.float64).mean() for x in got['ours']]):.6f}; torch reserved at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
    dining.end()


def picture(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ours, old, traced = (np.load(p) for p in (a.kernels, a.mitsuba, a.traced))
    pick = lambda d, v, key: d[key][int(np.argmin(np.abs(d["v"] - v).sum(1)))].astype(np.float64)
    shown = lambda x: np.where(np.clip(x, 0, 1) <= .0031308, 12.92 * np.clip(x, 0, 1), 1.055 * np.clip(x, 0, 1) ** (1 / 2.4) - .055)
    blocks = lambda x: x[:x.shape[0] // 8 * 8, :x.shape[1] // 8 * 8].reshape(x.shape[0] // 8, 8, x.shape[1] // 8, 8, 3).mean((1, 3, 4))
    fig, axes = plt.subplots(2 * len(a.at), 3, figsize=(12, 8.4 * len(a.at)), layout="constrained")
    for i, k in enumerate(a.at):
        v = ours["v"][k]
        x, y, z = pick(ours, v, "ours"), pick(old, v, "ours"), pick(traced, v, "traced")
        level, scale = blocks(z).mean(), 1 / max(np.percentile(z, 99), 1e-9)
        for ax, image, name in zip(axes[2 * i], (x, y, z), ("kernels, 64 samples", "Mitsuba (former path), 64 samples", "path traced, 1,024 samples")):
            ax.imshow(shown(image * scale)); ax.set_title(f"frame {k}: {name}\nmean light {image.mean():.5f}", fontsize=9)
        for ax, (p, q), name in zip(axes[2 * i + 1], ((x, z), (y, z), (x, y)), ("kernels - path traced", "Mitsuba - path traced", "kernels - Mitsuba")):
            d = (blocks(p) - blocks(q)) / level
            shade = ax.imshow(d, cmap="RdBu_r", vmin=-.3, vmax=.3, interpolation="nearest")
            ax.set_title(f"{name}\nblocks of 8 x 8, relative L2 {np.linalg.norm(blocks(p) - blocks(q)) / np.linalg.norm(blocks(q)):.2%} (nothing cut)", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(shade, ax=axes[1::2].ravel().tolist(), shrink=.5, label="difference, in units of the frame's mean light")
    fig.savefig(a.out, dpi=90)
    print(a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("render")
    r.add_argument("generator"), r.add_argument("out")
    r.add_argument("--way", choices=("kernels", "mitsuba"), default="kernels")
    r.add_argument("--small", type=float, default=None)
    r.add_argument("--frames", type=int, default=48)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--count", type=int, default=48)
    r.add_argument("--size", type=int, nargs=2, default=(512, 512))
    r.add_argument("--spp", type=int, default=64)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--samples", type=int, default=0)
    p = sub.add_parser("picture")
    p.add_argument("kernels"), p.add_argument("mitsuba"), p.add_argument("traced"), p.add_argument("out")
    p.add_argument("--at", type=int, nargs="*", default=(0, 16, 32))
    a = ap.parse_args()
    (render if a.what == "render" else picture)(a)


if __name__ == "__main__":
    main()
