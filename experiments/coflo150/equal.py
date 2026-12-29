"""equal.py generator.pt out.json [small]: the error of one image of the first-hit pipeline and of path tracing by samples a pixel, against 8,192 path-traced samples, at three frames of the motion."""

import json
import sys

import dining                                                           # first
import mitsuba as mi
import numpy as np
from coflo.training.global_training import load
from profile_moving import path_of
from reference import render


def errors(x, y):
    """relative L2; the median over the pixels of the absolute error over the mean of the reference; the same L2 on 8 x 8 blocks."""
    b = lambda z: z.reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    l2 = lambda p, q: float(np.sqrt(((p - q) ** 2).mean()) / q.mean())
    clip = np.percentile(y, 99.9)                                       # (single very bright samples of the path tracer decide a plain L2)
    return dict(l2=l2(np.minimum(x, clip), np.minimum(y, clip)), median=float(np.median(np.abs(x - y).mean(2)) / y.mean()), blocks=l2(b(np.minimum(x, clip)), b(np.minimum(y, clip))), light=float(x.mean() / y.mean()))


def main():
    model, meta = load(sys.argv[1])
    P, out = meta["settings"], []
    room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
    renderer = room.renderer(model, links=P["links"], rays=P["rays"], small=float(sys.argv[3]) if len(sys.argv) > 3 else None, reconstructor=None)
    for k in (0, 16, 32):
        room.place(path_of(k, 48))
        renderer.update()
        y = render(room.scene, 8, 8192, 77000 + k * 1000)[0].astype(np.float64)
        row = dict(frame=k, ours={}, traced={})
        for spp in (1, 4, 16, 64):
            x = sum(renderer.image(min(spp, 16), 500 + j)[0] for j in range(max(1, spp // 16))) / max(1, spp // 16)
            row["ours"][spp] = errors(x.cpu().numpy().reshape(512, 512, 3), y)
        for spp in (1, 4, 16, 64, 256, 1024):
            row["traced"][spp] = errors(render(room.scene, 8, spp, 31000 + spp, each=min(spp, 64))[0].astype(np.float64), y)
        out.append(row)
        print(json.dumps(row), flush=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    dining.end()


if __name__ == "__main__":
    main()
