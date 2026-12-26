"""against_movie.py new.npz [old.npz]: images of the moving Dining Room (movie.py) against the path-traced frames of WL150 (results/coflo150/movie.npz) and against that batch's own images: relative L2 of 8 x 8 blocks and
the light, of the whole image and of the part read from the state, medians over the frames."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo150"))
from report import l2                                                   # noqa: E402

new = np.load(sys.argv[1])
old = np.load(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "results" / "coflo150" / "movie.npz")
f = lambda z, k, i: z[k][i].astype(np.float64)
rows = []
for i in range(len(new["ours"])):
    k = int(np.argmin(np.abs(old["v"] - new["v"][i]).sum(1)))           # the same placement
    assert np.allclose(old["v"][k], new["v"][i])
    whole, state = l2(f(new, "ours", i), f(old, "traced", k)), l2(f(new, "ours", i) - f(new, "camera", i), f(old, "traced", k) - f(old, "traced_one", k))
    before, state_before = l2(f(old, "ours", k), f(old, "traced", k)), l2(f(old, "ours", k) - f(old, "camera", k), f(old, "traced", k) - f(old, "traced_one", k))
    between = l2(f(new, "ours", i), f(old, "ours", k))
    rows.append((whole["blocks"], whole["light"], state["blocks"], state["light"], before["blocks"], before["light"], state_before["blocks"], state_before["light"], between["blocks"], between["light"]))
m = np.median(np.array(rows), 0)
print(f"{len(rows)} frames, medians (%): against path tracing: whole image blocks {m[0]:.2f}, light {m[1]:+.2f}; state's part blocks {m[2]:.2f}, light {m[3]:+.2f}")
print(f"   WL150's images of the same frames: whole {m[4]:.2f}, {m[5]:+.2f}; state's part {m[6]:.2f}, {m[7]:+.2f};  these against WL150's: blocks {m[8]:.2f}, light {m[9]:+.2f}")
