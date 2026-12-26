"""coupling_images.py new.npz old.npz: the images of two runs of movie.py on the same frames against each other, for a change that is meant to leave the numbers as they are.

against_movie.py compares images with the path-traced frames; the images of the code before a change (results/coflo150a/final/movie_*.npz) have no path-traced part, so this
gives what is left: per frame the relative L2 of 8 x 8 blocks (both cut at the 99.9th percentile of the old one, experiments/coflo150/report.py: l2) and the mean light, of the
whole image and of the part read from the state (ours - camera), new against old; medians and the largest over the frames. The camera pass and the caustic chains draw other
samples in every run: two runs of the same code differ by what the last line of WL150A's comparison says (about 0.2 % of blocks)."""
import sys

import numpy as np


def l2(x, y):
    """experiments/coflo150/report.py: l2 (that module imports the plotting of the reports)."""
    c = np.percentile(y, 99.9)
    a, b = np.minimum(x, c), np.minimum(y, c)
    block = lambda z: z.reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    f = lambda p, q: float(100 * np.sqrt(((p - q) ** 2).mean()) / q.mean())
    return dict(pixels=f(a, b), blocks=f(block(a), block(b)), light=float(100 * (x.mean() / y.mean() - 1)))


new, old = np.load(sys.argv[1]), np.load(sys.argv[2])
f = lambda z, k, i: z[k][i].astype(np.float64)
rows = []
for i in range(len(new["ours"])):
    k = int(np.argmin(np.abs(old["v"] - new["v"][i]).sum(1)))           # the same placement
    assert np.allclose(old["v"][k], new["v"][i])
    whole, state = l2(f(new, "ours", i), f(old, "ours", k)), l2(f(new, "ours", i) - f(new, "camera", i), f(old, "ours", k) - f(old, "camera", k))
    rows.append((whole["blocks"], whole["light"], state["blocks"], state["light"]))
m, a = np.median(np.array(rows), 0), np.abs(np.array(rows)).max(0)
print(f"{len(rows)} frames, new against old (%): whole image blocks median {m[0]:.3f} (most {a[0]:.3f}), light {m[1]:+.3f} (most {a[1]:.3f}); "
      f"state's part blocks {m[2]:.3f} (most {a[2]:.3f}), light {m[3]:+.3f} (most {a[3]:.3f})")
