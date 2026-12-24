"""Development only: what the untrained and briefly trained arms do on a validation record (moments aggregated)."""
import sys, lib145 as B
from lib145 import torch
from pathlib import Path
D = Path("results/coflo145/dev2"); room = B.Room(); d = torch.load(D / "val/val000.pt", weights_only=False); u = B.Unit(room, d); again = d["again"].cuda().float(); t = u.target.float(); m = .5 * (t + again)
cen = lambda x: x.view(288, 64, 25, 121, 3)
views = dict(node=lambda x: x, bin=lambda x: x.sum(2), patch=lambda x: x.sum((1, 2)), space=lambda x: cen(x).sum((1, 3)))
rel = lambda a, b: {k: round(float((f(a) - f(b)).norm() / f(b).norm()) * 100, 2) for k, f in views.items()}
print("target noise", rel(t, again), "loss of the other estimate", float((((again - t) / u.den) ** 2).mean()))
for arm in "AZL":
    c = torch.load(D / f"{arm}_1.pt", weights_only=False); net = B.model(arm).cuda(); net.load_state_dict(c["state"])
    p = B.SCALE * B.outgoing(arm, net, room, u); print(arm, c["parameters"], rel(p, m), "flux", (p.sum((0, 1, 2)) / m.sum((0, 1, 2))).tolist())
