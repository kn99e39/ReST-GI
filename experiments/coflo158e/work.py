"""work.py NET OUT.json: every own kernel of the Spaceship's frame at 4 samples, awaited one by one, by stage; torch's own work by the profiler"""
import collections, json, os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from coflo.physical import cuda_kernel as CK, ray_kernel as RK, stages as ST
from torch.profiler import ProfilerActivity, profile, record_function
now, wait = time.perf_counter, torch.cuda.synchronize
s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update()
def frame(k, seed): s.place(S.path_of(k % 48)); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(60): frame(k, k)
t_ = []
for k in range(48): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t))
print("frame %.2f ms, generator %s" % (np.median(t_), r.generator is not None if hasattr(r, "generator") else "?"), "memory %.2f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
q, kinds = [], [CK.Kernel, RK.RayKernel]; calls, lap = [x.__call__ for x in kinds], ST.Stages.lap
def around(call, mark):
    def run(self, lanes, *a): wait(); t = now(); o = call(self, lanes, *a); wait(); q.append((self.name + mark, now() - t, lanes)); return o
    return run
ST.Stages.lap = lambda self, name, *a, **b: (q.append(("| " + name, 0, 0)), lap(self, name, *a, **b))[1]
for x, c, m in zip(kinds, calls, ("", "*")): x.__call__ = around(c, m)
out, n = collections.defaultdict(lambda: [0, 0., 0]), 12
for k in range(n):
    q.clear(); frame(4 * k, 200 + k); mine = []; q.append(("| image", 0, 0))
    for a, t, l in q:
        if a[0] == "|":
            for b, u, m in mine: v = out[a[2:], b]; v[0] += 1; v[1] += u; v[2] += m
            mine = []
        else: mine.append((a, t, l))
for x, c in zip(kinds, calls): x.__call__ = c
rows = sorted(((s_, a, c / n, 1e3 * t / n - .012 * c / n, l / c) for (s_, a), (c, t, l) in out.items()), key=lambda v: -v[3]); by = collections.Counter()
for v in rows: by[v[0]] += v[3]
print("own kernels %.2f ms:" % sum(v[3] for v in rows), {k: round(x, 2) for k, x in by.items()}, flush=True)
for s_, a, c, t, l in rows[:52]: print(f"   {t:6.3f} ms  {a:22s} {s_:10s} {c:4.1f} x {int(l)}")
def marked(self, name, *a, **b):
    with record_function("STAGE " + name): pass
    return lap(self, name, *a, **b)
ST.Stages.lap = marked
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for k in range(4):
        wait()
        with record_function("FRAME"): frame(8 * k, 300 + k), wait()
p.export_chrome_trace(sys.argv[2]); sys.stdout.flush(); os._exit(0)
