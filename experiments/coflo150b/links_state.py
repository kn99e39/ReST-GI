"""links_state.py generator.pt out.npz [at=[5,17,29]] [small=0.04] [set={..}] [points=1000000]: the state of the moving Dining Room that the camera reads, at random points (a patch that
the state holds, a direction bin, a place in both), after whole frames of the motion up to the frames ``at`` (profile_moving.path_of(k, 40)); set: settings of the link relation beside the
generator's. links_state.py compare a.npz b.npz: two such files against each other, frame by frame: the relative root mean square of the difference and its largest value."""
import json
import sys

import numpy as np

if sys.argv[1] == "compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    for name in a.files:
        x, y = a[name].astype(np.float64), b[name].astype(np.float64)
        print(f"{name}: {len(x):,} points, relative rms of the difference {np.sqrt(((x - y) ** 2).mean() / (y ** 2).mean()):.3e}, largest difference {np.abs(x - y).max() / np.abs(y).max():.3e} of the largest value, "
              f"points that differ at all {int((x != y).any(1).sum()):,}, sum {x.sum() / y.sum() - 1:+.3e}")
    sys.exit(0)

import dining                                                           # first
import torch
from coflo.training.global_training import load
from coflo.transport.split_states import NOBODY
from profile_moving import path_of
from train import DEFAULTS

P = dict(DEFAULTS, at=[5, 17, 29], set={}, points=1000000)
P.update({k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[3:])})
model, meta = load(sys.argv[1])
P.update({k: meta["settings"][k] for k in ("patch_size", "budget", "links", "rays")})
room = dining.Room(512, 512, P["patch_size"], P["budget"], log=lambda s: None).compile()
R = room.renderer(model, links=dict(P["links"], **P["set"]), rays=P["rays"], small=P["small"], reconstructor=None)
car, out = room.carrier, {}
draw = torch.Generator(device="cuda").manual_seed(7)
held = torch.nonzero(R.read.slot[:car.NP] != NOBODY)[:, 0]
patch = held[torch.randint(len(held), (P["points"],), device="cuda", generator=draw)]
bins = torch.randint(car.NB, (P["points"],), device="cuda", generator=draw)
q = torch.rand((P["points"], 4), dtype=torch.float64, device="cuda", generator=draw)
for k in range(max(P["at"]) + 1):
    room.place(path_of(k, 40))
    R.update()
    if k in P["at"]:
        got = torch.cat([R.state.radiance(patch[s:s + (1 << 17)], bins[s:s + (1 << 17)], q[s:s + (1 << 17)]).float() for s in range(0, P["points"], 1 << 17)])
        out[f"frame_{k}"] = got.cpu().numpy()
        print(f"frame {k}: {len(R.coupling.rel.row):,} entries, mean of the state at {P['points']:,} points on {len(held)} of {car.NP} patches {float(got.double().mean()):.6f}", flush=True)
np.savez(sys.argv[2], **out)
print(f"device memory of torch at most {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
dining.end()
