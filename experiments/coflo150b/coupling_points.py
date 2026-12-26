"""coupling_points.py out.npz [small=0.04] [frames=[3,17,31]] [points=1000000] [generator=path]: the read state of the moving Dining Room at random points, for a comparison of two versions of the code.
coupling_points.py compare before.npz after.npz: how far the two are apart.

At three frames of the motion of profile_moving.py (of 48) the state that the camera reads is asked at a million points: a patch that the state has rows for, a direction bin, a place on the patch and
in the bin, the same in every run. The frames before each of them are run through as well, so that what is kept from one build to the next (the link relation, the factors of the generator) has the
same history in both versions. Read 131,072 points at a time, the way a camera with one sample a pixel reads: from the numbers of the lobes.

compare: per frame the relative rms of the difference (L2 of the difference over L2 of the first), the largest difference over the mean of the first, and the light (sum) of the second over the first."""
import json
import sys

import numpy as np

if len(sys.argv) > 1 and sys.argv[1] == "compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    assert np.array_equal(a["frames"], b["frames"]) and np.array_equal(a["patch"], b["patch"]) and np.array_equal(a["bins"], b["bins"]) and np.array_equal(a["q"], b["q"]), "other points"
    worst = 0.
    for k, x, y in zip(a["frames"], a["values"].astype(np.float64), b["values"].astype(np.float64)):
        rms = float(np.sqrt(((x - y) ** 2).sum() / (x ** 2).sum()))
        worst = max(worst, rms)
        print(f"frame {int(k)}: {len(x):,} points, relative rms of the difference {rms:.3e}, largest difference over the mean {float(np.abs(x - y).max() / x.mean()):.3e}, light {float(y.sum() / x.sum()) - 1:+.3e}")
    print(f"largest relative rms {worst:.3e}")
    sys.exit(0)

import dining                                                           # first
import torch
from coflo.training.global_training import load
from coflo.transport.split_states import NOBODY
from profile_moving import path_of

P = dict(small=None, frames=[3, 17, 31], points=1000000, generator="C:/Projects/ReST-GI/results/coflo150/train_1/generator.pt", of=48)
P.update({k: v if k == "generator" else json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[2:])})
model, meta = load(P["generator"])
S = meta["settings"]
room = dining.Room(512, 512, S["patch_size"], S["budget"], log=lambda s: None).compile()
R = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"])
car, dev = room.carrier, room.carrier.device
gen = torch.Generator(device="cpu").manual_seed(150)
read = torch.nonzero(R.read.slot[:car.NP] != NOBODY)[:, 0].cpu()         # the patches that the state has rows for
n = int(P["points"])
patch = read[torch.randint(len(read), (n,), generator=gen)]
bins = torch.randint(car.NB, (n,), generator=gen)
q = torch.rand((n, 4), generator=gen, dtype=torch.float64)
values = []
for k in range(max(P["frames"]) + 1):
    room.place(path_of(k, int(P["of"])))
    R.update()
    if k in P["frames"]:
        got = [R.state.radiance(patch[at].to(dev), bins[at].to(dev), q[at].to(dev)).float().cpu() for at in torch.arange(n).split(1 << 17)]
        values.append(torch.cat(got).numpy())
        print(f"frame {k}: mean {float(values[-1].astype(np.float64).mean()):.6f}, {len(R.coupling.rel.row):,} entries", flush=True)
np.savez(sys.argv[1], frames=np.array(P["frames"]), patch=patch.numpy(), bins=bins.numpy(), q=q.numpy(), values=np.stack(values))
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
dining.end()
