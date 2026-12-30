"""reads.py: which patches the camera of the Spaceship reads at 4 samples, frame by frame"""
import os, sys
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from coflo.rendering import kernel_camera as KC
s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update(); got = []
start = KC.KernelCamera.start
def spy(self, *a, **k): o = start(self, *a, **k); got.append(o); return o
KC.KernelCamera.start = spy; P = r.carrier.NP; area = r.carrier.patch_area[:P]; lob = torch.zeros(P, dtype=torch.bool, device="cuda"); lob[r.states.split.lobed_patches] = True
for k in (0, 8, 16, 24, 32, 40):
    got.clear(); s.place(S.path_of(k)); r.update(view=dict(spp=4, seed=1)); r.image(4, 1); out, rec, reads, count, *_ = got[-1]; n = int(count); p = rec["patch"][:n].long(); m = torch.bincount(p[p >= 0], minlength=P); on = m > 0
    print(f"frame {k}: {n} records, patches read {int(on.sum())} of {P} ({float(on.float().mean()):.3f}); lobed {int((on & lob).sum())} of {int(lob.sum())}; of the narrow surfaces nobody reads: {int(r.chains.patches.sum()) if r.chains.patches.dtype == torch.bool else len(r.chains.patches)}")
os._exit(0)
