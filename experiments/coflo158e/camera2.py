"""camera2.py NET: the camera's first_hit of the Spaceship at 4 samples for several ways to gather the lanes (COFLO_GATHER is read when a camera is made): time and the image's distance from the first"""
import os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from coflo.physical import ray_kernel as RK
now, wait = time.perf_counter, torch.cuda.synchronize
s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update(); print("sorts:", RK.OPTIX.sorts, flush=True)
def frame(k, seed): s.place(S.path_of(k % 48)); r.update(view=dict(spp=4, seed=seed)); return r.image(4, seed)[0]
for k in range(12): frame(k, k)
call, base = RK.RayKernel.__call__, None
for how in os.environ.get("HOWS", "0 1 2 3 4").split():
    os.environ["COFLO_GATHER"] = how; frame(0, 1), frame(1, 1); q = {}
    t_ = []
    for k in range(24): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t))
    def run(self, lanes, *a): wait(); t = now(); o = call(self, lanes, *a); wait(); q.setdefault(self.name, []).append(1e3 * (now() - t)); return o
    RK.RayKernel.__call__ = run
    for k in range(12): frame(4 * k, 200 + k)
    RK.RayKernel.__call__ = call; x = frame(16, 7).double(); base = x if base is None else base
    print(how, "frame %.2f ms" % np.median(t_), {n: round(float(np.median(v)), 3) for n, v in q.items() if max(v) > .1}, "off the first by %.2e, mean %.6f" % (float((x - base).norm() / base.norm()), float(x.mean())), "used", round(sum(len(v) for v in q.values()) / 12, 1), flush=True)
os._exit(0)
