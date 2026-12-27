"""against_before.py new.npz before.npz: images of the moving Dining Room (movie.py) of a new state of the code against the path-traced frames of WL150 (results/coflo150/movie.npz) and against the images
that an earlier state of the code made of the same frames with the same samples: relative L2 of 8 x 8 blocks and the light, of the whole image and of the part read from the state, medians and the largest over the frames."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo150"))
from report import l2                                                   # noqa: E402

new, before = np.load(sys.argv[1]), np.load(sys.argv[2])
traced = np.load(Path(__file__).resolve().parents[2] / "results" / "coflo150" / "movie.npz")
f = lambda z, k, i: z[k][i].astype(np.float64)
rows = []
for i in range(len(new["ours"])):
    k = int(np.argmin(np.abs(traced["v"] - new["v"][i]).sum(1)))        # the same placement
    j = int(np.argmin(np.abs(before["v"] - new["v"][i]).sum(1)))
    assert np.allclose(traced["v"][k], new["v"][i]) and np.allclose(before["v"][j], new["v"][i])
    state = lambda z, n: f(z, "ours", n) - f(z, "camera", n)
    whole, part = l2(f(new, "ours", i), f(traced, "traced", k)), l2(state(new, i), f(traced, "traced", k) - f(traced, "traced_one", k))
    was, was_part = l2(f(before, "ours", j), f(traced, "traced", k)), l2(state(before, j), f(traced, "traced", k) - f(traced, "traced_one", k))
    between, between_part, between_camera = l2(f(new, "ours", i), f(before, "ours", j)), l2(state(new, i), state(before, j)), l2(f(new, "camera", i), f(before, "camera", j))
    rows.append((whole["blocks"], whole["light"], part["blocks"], part["light"], was["blocks"], was["light"], was_part["blocks"], was_part["light"],
                 between["blocks"], between["light"], between_part["blocks"], between_part["light"], between_camera["blocks"], between_camera["light"]))
rows = np.array(rows); m, top = np.median(rows, 0), np.abs(rows).max(0)
print(f"{len(rows)} frames, medians (%): against path tracing: whole image blocks {m[0]:.2f}, light {m[1]:+.2f}; state's part blocks {m[2]:.2f}, light {m[3]:+.2f}")
print(f"   the images before, same frames: whole {m[4]:.2f}, {m[5]:+.2f}; state's part {m[6]:.2f}, {m[7]:+.2f}")
print(f"   new against before: whole blocks {m[8]:.3f} (largest {top[8]:.3f}), light {m[9]:+.3f} (largest {top[9]:.3f}); state's part blocks {m[10]:.3f} (largest {top[10]:.3f}), light {m[11]:+.3f};"
      f" camera's part blocks {m[12]:.3f} (largest {top[12]:.3f}), light {m[13]:+.3f}")
