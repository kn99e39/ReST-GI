"""walk3.py NET: the chains' walk of the Spaceship for several ways to gather the lanes; and which of the camera's records there are (reads.py)"""
import os, sys, time
from pathlib import Path
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from coflo.physical import ray_kernel as RK
from coflo.physical.cuda_kernel import Program
now, wait = time.perf_counter, torch.cuda.synchronize; F = Path("C:/Projects/ReST-GI_wt150b/coflo/transport/delta_chains.cu")
s = S.Ship(True).compile(); d = s.canopy(); call, base = RK.RayKernel.__call__, None
def frame(k, seed): s.place(S.path_of(k % 48)); r.update(view=dict(spp=4, seed=seed)); return r.image(4, seed)[0]
for how in (0, 1, 2, 3, 0):
    os.environ["COFLO_GATHER"] = str(how); s.place(S.path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update(); q, t_ = {}, []
    for k in range(66): frame(k, k)
    for k in range(24): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t))
    def run(self, lanes, *a): wait(); t = now(); o = call(self, lanes, *a); wait(); q.setdefault(self.name, []).append(1e3 * (now() - t)); return o
    RK.RayKernel.__call__ = run
    for k in range(12): frame(4 * k, 200 + k)
    RK.RayKernel.__call__ = call; x = frame(16, 7).double(); base = x if base is None else base
    print(how, "frame %.2f ms" % np.median(t_), {n: round(float(np.median(v)), 3) for n, v in q.items() if n in ("walk", "first_hit", "pilot")}, "off the first by %.2e, mean %.6f" % (float((x - base).norm() / base.norm()), float(x.mean())), flush=True)
os._exit(0)
