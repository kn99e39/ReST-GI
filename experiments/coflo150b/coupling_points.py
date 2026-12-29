"""coupling_points.py out.npz [small=0.04] [frames=[3,17,31]] [points=1000000] [generator=path]: the read state of the moving Dining Room at random points, for a comparison of two versions of the code.
coupling_points.py compare before.npz after.npz: how far the two are apart.

At three frames of the motion of profile_moving.py (of 48) the state that the camera reads is asked at a million points: a patch that the state has rows for, a direction bin, a place on the patch and
in the bin, the same in every run. The frames before each of them are run through as well, so that what is kept from one build to the next (the link relation, the factors of the generator) has the
same history in both versions. Read 131,072 points at a time, the way a camera with one sample a pixel reads: from the numbers of the lobes.

compare: per frame the relative rms of the difference (L2 of the difference over L2 of the first), the largest difference over the mean of the first, and the light (sum) of the second over the first.
The brightest thousandth of the points holds nine tenths of that L2 (the room's lamps and what they light), so the same is given where they do not decide: for the points of every band of
brightness (by the largest colour of the first, the points that are zero in both apart), and for the points of every patch that has more than 20 of them. The last line has the largest of each over the
frames; two runs of one code tell what of it is theirs (a kept draw of the caustic chains, the order of sums on the device)."""
import json
import sys

import numpy as np

if len(sys.argv) > 1 and sys.argv[1] == "compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    assert np.array_equal(a["frames"], b["frames"]) and np.array_equal(a["patch"], b["patch"]) and np.array_equal(a["bins"], b["bins"]) and np.array_equal(a["q"], b["q"]), "other points"
    worst, patch, edges = np.zeros(3), a["patch"], (0., .25, .5, .75, .9, .99, .999, 1.)
    part = lambda d, x: float(np.sqrt(d.sum() / max(x.sum(), 1e-300)))
    for k, x, y in zip(a["frames"], a["values"].astype(np.float64), b["values"].astype(np.float64)):
        x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
        d, size = ((x - y) ** 2).sum(1), (x ** 2).sum(1)
        rms = part(d, size)
        print(f"frame {int(k)}: {len(x):,} points, relative rms of the difference {rms:.3e}, largest difference over the mean {float(np.abs(x - y).max() / x.mean()):.3e}, light {float(y.sum() / x.sum()) - 1:+.3e}")
        top, dark = np.abs(x).max(1), (np.abs(x).max(1) == 0) & (np.abs(y).max(1) == 0)
        lit = np.flatnonzero(~dark)
        lit = lit[np.argsort(top[lit], kind="stable")]
        bands = [lit[int(lo * len(lit)):int(hi * len(lit))] for lo, hi in zip(edges[:-1], edges[1:])]
        by_band = [part(d[at], size[at]) for at in bands]
        print(f"  {int(dark.sum()):,} points are zero in both. The others by their brightness, dimmest first (share of the points: relative rms; share of the L2): "
              + ", ".join(f"{hi - lo:.3f}: {r:.2e}; {size[at].sum() / size.sum():.3f}" for lo, hi, at, r in zip(edges[:-1], edges[1:], bands, by_band)))
        count = np.bincount(patch)
        on = np.flatnonzero(count > 20)
        by_patch = np.sqrt(np.bincount(patch, d)[on] / np.maximum(np.bincount(patch, size)[on], 1e-300))
        most = np.argsort(by_patch)[-3:][::-1]
        print(f"  {len(on):,} patches with more than 20 points, relative rms of a patch: median {np.median(by_patch):.2e}, 99 % of them below {np.quantile(by_patch, .99):.2e}, largest {by_patch.max():.2e} "
              f"(patches {', '.join(f'{int(on[m])}: {by_patch[m]:.2e}' for m in most)})")
        worst = np.maximum(worst, (rms, max(by_band), by_patch.max()))
    print(f"largest relative rms {worst[0]:.3e}; of a band of brightness {worst[1]:.3e}; of a patch {worst[2]:.3e}")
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
R = room.renderer(model, links=S["links"], rays=S["rays"], factors=.1, small=P["small"], reconstructor=None)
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
