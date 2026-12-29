"""score.py file.npz.. : both ways against the 1,024-sample image of the way without maps. For the Dining Room: dining_none.npz dining_points.npz"""
import sys, numpy as np
f = {}
for p in sys.argv[1:]:
    d, way = np.load(p), "none" if "none" in p else "points"
    for k in d.files:
        c, *w, s = k.split(", ")
        f[(k.rsplit(", ", 2)[0], w[-1], s) if w and w[-1] in ("none", "points") else (c, way, s)] = d[k].astype(np.float64)
curve = lambda x: np.where((x := np.clip(x, 0, 1)) <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
psnr = lambda x, y: -10 * np.log10(((curve(x) - curve(y)) ** 2).mean())
b = lambda x: x[:x.shape[0] // 8 * 8, :x.shape[1] // 8 * 8].reshape(x.shape[0] // 8, 8, x.shape[1] // 8, 8, 3).mean((1, 3))
off = lambda x, y: 100 * (np.abs(curve(x) - curve(y)).mean(-1) * 255 > 16).mean()
for c in dict.fromkeys(k[0] for k in f):
    y = f[c, "none", "many"]
    for s in ("1", "4"):
        print(f"{c:28s} {s} spp  " + "  |  ".join(f"{w}: {np.mean([psnr(x, y) for x in f[c, w, s]]):5.2f} dB, visibly off {np.mean([off(x, y) for x in f[c, w, s]]):5.2f} %" for w in ("none", "points")))
    z = f[c, "points", "many"]
    print(f"{c:28s} 1,024 spp, points against none: {psnr(z, y):5.2f} dB, visibly off {off(z, y):.2f} %, blocks {100 * np.sqrt(((b(z) - b(y)) ** 2).mean()) / y.mean():.2f} % of the mean, light {100 * z.mean() / y.mean():.2f} %")
