"""work.py name=value ..: every kernel of a frame at 1 sample, awaited one by one, by stage, for a rule of the directions (three economies otherwise); torch's work by the profiler (work.json, by_stage.py)"""
import collections, os, sys, time
import dining, numpy as np, torch
from frame import N, to, wait
from profile_moving import path_of
from coflo.physical import cuda_kernel as CK, ray_kernel as RK, stages as ST
from coflo.training.global_training import load
from torch.profiler import ProfilerActivity, profile, record_function
how, now = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}, time.perf_counter
model, meta = load(os.environ["COFLO153_MODEL"]); P = meta["settings"]
room = dining.Room(N, N, P["patch_size"], P["budget"], log=lambda s: None).compile(); room.place(path_of(0, 48))
r = room.renderer(model, links=P["links"], rays=P["rays"], **how); r.update(); k = 0
while k < 41 or r.points.standing.count < r.points.standing.passes: to(room, k, 41), r.update(view=dict(spp=4, seed=k)), r.image(4, 5); k += 1
t_ = []
for k in range(44): wait(); t = now(); to(room, k, 41), r.update(view=dict(spp=4, seed=k)), r.image(4, k), wait(); t_.append(1e3 * (now() - t))
print("frame %.2f ms" % np.median(t_[3:]), flush=True)
q, kinds = [], [CK.Kernel, RK.RayKernel]; calls, lap = [x.__call__ for x in kinds], ST.Stages.lap
def around(call, mark):
    def run(self, lanes, *a): wait(); t = now(); o = call(self, lanes, *a); wait(); q.append((self.name + mark, now() - t, lanes)); return o
    return run
ST.Stages.lap = lambda self, name, *a, **b: (q.append(("| " + name, 0, 0)), lap(self, name, *a, **b))[1]
for x, c, m in zip(kinds, calls, ("", "*")): x.__call__ = around(c, m)
out, n = collections.defaultdict(lambda: [0, 0., 0]), 8
for k in range(n):
    q.clear(); to(room, k, 41), r.update(view=dict(spp=4, seed=k)), r.image(4, k); mine = []
    for a, t, l in q:
        if a[0] == "|":
            for b, u, m in mine: v = out[a[2:], b]; v[0] += 1; v[1] += u; v[2] += m
            mine = []
        else: mine.append((a, t, l))
for x, c in zip(kinds, calls): x.__call__ = c
rows = sorted(((s, a, c / n, 1e3 * t / n - .012 * c / n, l / c) for (s, a), (c, t, l) in out.items()), key=lambda v: -v[3]); by = collections.Counter()
for v in rows: by[v[0]] += v[3]
print("own kernels %.2f ms:" % sum(v[3] for v in rows), {k: round(x, 2) for k, x in by.items()}, flush=True)
for s, a, c, t, l in rows[:46]: print(f"   {t:6.3f} ms  {a:16s} {s:10s} {c:4.1f} x {int(l)}")
def marked(self, name, *a, **b):
    with record_function("STAGE " + name): pass
    return lap(self, name, *a, **b)
ST.Stages.lap = marked
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for k in range(4):
        wait()
        with record_function("FRAME"): to(room, k, 41), r.update(view=dict(spp=4, seed=k)), r.image(4, k), wait()
p.export_chrome_trace("C:/Projects/ReST-GI/results/spaceship/opt/work_d.json"); dining.end()
