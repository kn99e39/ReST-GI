"""one_sample.py generator.pt movie.npz out.json out.npz [small]: images of one sample a pixel along the motion of the Dining Room (48 frames, 512 x 512): Mitsuba's path tracer, the first-hit pipeline with the
sky's direct light by the camera's light sample, and with the sky from the points of the source state; against 1,024 path-traced samples (movie.npz, experiments/coflo150/movie.py). Of every image:

  visible   the share of the pixels that are visibly off: the mean of the three colours as displayed (cut at the 97th percentile of the reference, gamma 2.2) more than 16 of 255 from the reference
  display   the mean of that difference, in 255ths
  median    the median pixel's error, of the mean of the reference; rms: the root of the mean square of it; blocks: relative L2 of 8 x 8 blocks, cut at the 99.9th percentile; light: the mean over the reference's

and at a few frames the same for the pipeline's own images without noise (1,024 samples), and for the path tracer with as many samples as take the time of a frame. The motion begins at frame 0: the light
past the standing shapes (coflo.transport.standing_light) has 8 passes there, and one more at every frame."""
import json
import sys
import time

import dining                                                           # first
import numpy as np
import torch
from profile_moving import path_of
from reference import render

from coflo.training.global_training import load

SKY, MORE, EQUAL = dict(suns=4), (0, 12, 24, 36), 32


def measures(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    cut, top = np.percentile(y, 97), np.percentile(y, 99.9)
    show = lambda z: np.clip(z / cut, 0, 1) ** (1 / 2.2)
    block = lambda z: np.minimum(z, top).reshape(64, 8, 64, 8, 3).mean((1, 3))
    s, level = 255 * np.abs(show(x) - show(y)).mean(2), y.mean()
    return dict(visible=float((s > 16).mean()), display=float(s.mean()), median=float(np.median(np.abs(x - y).mean(2)) / level), rms=float(np.sqrt(((np.minimum(x, top) - np.minimum(y, top)) ** 2).mean()) / level),
                blocks=float(np.sqrt(((block(x) - block(y)) ** 2).sum() / (block(y) ** 2).sum())), light=float(x.mean() / level - 1))


def main():
    model, meta = load(sys.argv[1])
    P, movie, t0 = meta["settings"], np.load(sys.argv[2])["traced"], time.time()
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    r = room.renderer(model, links=P["links"], rays=P["rays"], small=float(sys.argv[5]) if len(sys.argv) > 5 else None, sky=SKY, reconstructor=None)
    maps, standing, rows, kept = r.points.sky, r.points.standing, [], dict(path=[], camera=[], points=[])
    shape = lambda x: x.float().cpu().numpy().reshape(512, 512, 3)
    for k in range(48):
        room.place(path_of(k, 48))
        images = dict(path=render(room.scene, 8, 1, 5000 + k)[0])
        for way in ("camera", "points"):
            r.points.sky, r.points.standing = (maps, standing) if way == "points" else (None, None)
            r.update()
            images[way] = shape(r.image(1, 7000 + k)[0])
            if k in MORE:
                images[way + ", without noise"] = shape(sum(r.image(16, 100 * k + j)[0] for j in range(64)) / 64)
        if k in MORE:
            images["path, equal time"] = render(room.scene, 8, EQUAL, 6000 + k)[0]
        rows.append({name: measures(x, movie[k]) for name, x in images.items()} | dict(passes=standing.count))
        for name in ("path", "camera", "points"):
            kept[name].append(images[name].astype(np.float16))
        if k in MORE:
            for name in ("camera, without noise", "points, without noise", "path, equal time"):
                kept.setdefault(name, []).append(images[name].astype(np.float16))
    out = dict(sky=SKY, equal=EQUAL, frames=48, medians={name: {q: float(np.median([row[name][q] for row in rows if name in row])) for q in rows[0]["path"]} for name in rows[0] if name != "passes"}, rows=rows)
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    np.savez(sys.argv[4], more=np.array(MORE), **{k: np.stack(v) for k, v in kept.items()})
    for name, m in out["medians"].items():
        print(f"{name:24s}", {q: round(100 * v, 2) if q != "display" else round(v, 2) for q, v in m.items()})
    print(f"{time.time() - t0:.0f} s; {dining.bound()}")
    dining.end()


if __name__ == "__main__":
    main()
