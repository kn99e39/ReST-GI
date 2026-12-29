"""links_images.py generator.pt out.npz [every=4] [spp=64] [small=0.04] [set={..}]: images of the moving Dining Room as experiments/coflo150/movie.py makes them (48 frames of the motion, the
state built at every one of them, the same seeds), kept for every ``every``-th frame, with settings of the link relation beside the generator's (set={"probe":4}).
links_images.py compare new.npz [other.npz]: the kept images against the path-traced frames of WL150 (results/coflo150/movie.npz) and against another output of this script or of movie.py:
relative L2 of 8 x 8 blocks and the light (experiments/coflo150/report.py: l2), of the whole image and of the part read from the state, medians over the frames."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
if sys.argv[1] == "compare":
    sys.path.insert(0, str(HERE.parents[1] / "coflo150"))
    from report import l2                                               # noqa: E402
    new, traced = np.load(sys.argv[2]), np.load("C:/Projects/ReST-GI/results/coflo150/movie.npz")
    other = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    f = lambda z, k, i: z[k][i].astype(np.float64)
    same = lambda z, i: int(np.argmin(np.abs(z["v"] - new["v"][i]).sum(1)))     # the frame of the same placement
    rows = []
    for i in range(len(new["ours"])):
        k = same(traced, i)
        assert np.allclose(traced["v"][k], new["v"][i])
        whole, state = l2(f(new, "ours", i), f(traced, "traced", k)), l2(f(new, "ours", i) - f(new, "camera", i), f(traced, "traced", k) - f(traced, "traced_one", k))
        row = [whole["blocks"], whole["light"], state["blocks"], state["light"]]
        if other is not None:
            j = same(other, i)
            assert np.allclose(other["v"][j], new["v"][i])
            both, part = l2(f(new, "ours", i), f(other, "ours", j)), l2(f(new, "ours", i) - f(new, "camera", i), f(other, "ours", j) - f(other, "camera", j))
            was, was_part = l2(f(other, "ours", j), f(traced, "traced", k)), l2(f(other, "ours", j) - f(other, "camera", j), f(traced, "traced", k) - f(traced, "traced_one", k))
            row += [both["blocks"], both["light"], part["blocks"], part["light"], was["blocks"], was["light"], was_part["blocks"], was_part["light"]]
        rows.append(row)
    m, top = np.median(np.array(rows), 0), np.abs(np.array(rows)).max(0)
    print(f"{len(rows)} frames, medians (%): against path tracing: whole image blocks {m[0]:.2f}, light {m[1]:+.2f}; state's part blocks {m[2]:.2f}, light {m[3]:+.2f}")
    if other is not None:
        print(f"   the other images against path tracing: whole {m[8]:.2f}, {m[9]:+.2f}; state's part {m[10]:.2f}, {m[11]:+.2f}")
        print(f"   these against the other ones: whole image blocks {m[4]:.3f} (largest {top[4]:.3f}), light {m[5]:+.3f} (largest {top[5]:.3f}); state's part blocks {m[6]:.3f} (largest {top[6]:.3f}), "
              f"light {m[7]:+.3f} (largest {top[7]:.3f})")
    sys.exit(0)

import dining                                                           # first
import torch
from coflo.training.global_training import load
from profile_moving import path_of

P = dict(every=4, spp=64, small=None, set={})
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[3:])})
model, meta = load(sys.argv[1])
S, got = meta["settings"], dict(ours=[], camera=[], v=[])
room = dining.Room(512, 512, S["patch_size"], S["budget"], log=lambda s: None).compile()
R = room.renderer(model, links=dict(S["links"], **P["set"]), rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
shape = lambda x: x.float().cpu().numpy().reshape(512, 512, 3).astype(np.float16)
for k in range(48):
    v = path_of(k, 48)
    room.place(v)
    R.update()
    if k % P["every"]:
        continue
    n, x, y = max(1, P["spp"] // 16), 0., 0.
    for j in range(n):
        image, info = R.image(min(16, P["spp"]), 1000 * k + j)
        x, y = x + image / n, y + (info["EMIT"] + info["L1"]) / n
    got["ours"].append(shape(x)), got["camera"].append(shape(y)), got["v"].append(v)
    print(f"frame {k}: {float(got['ours'][-1].astype(np.float64).mean()):.5f}", flush=True)
np.savez(sys.argv[2], **{k: np.stack(x) for k, x in got.items()})
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
dining.end()
