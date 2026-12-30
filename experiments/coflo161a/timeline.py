"""timeline.py ship|dining [NET]: when the host sends every own kernel of a frame off and when the device does it (events on the stream), nothing awaited: where the device stands because the host is late. Means over frames; the longest waits with
what came before and after, and the host's time between the two"""
import collections, os, sys, time
what = sys.argv[1]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[2]); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.physical import cuda_kernel as CK, ray_kernel as RK, stages as ST
now, wait = time.perf_counter, torch.cuda.synchronize
def frame(k, seed): put(k); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(70): frame(k, k)
t_ = []
for k in range(48): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t))
print("frame %.2f ms" % np.median(t_), flush=True)
q, event, stage = [], lambda: torch.cuda.Event(enable_timing=True), [""]; kinds = [CK.Kernel, RK.RayKernel]; calls, lap = [x.__call__ for x in kinds], ST.Stages.lap
def around(call, mark):
    def run(self, lanes, *a): h = now(); e0 = event(); e0.record(); o = call(self, lanes, *a); e1 = event(); e1.record(); q.append((self.name + mark, h, now(), e0, e1)); return o
    return run
def lapped(self, name, *a, **b): q.append(("| " + name, now(), 0, None, None)); return lap(self, name, *a, **b)
n, gaps, idle, busy, unknown = 24, collections.defaultdict(lambda: [0, 0., 0.]), collections.Counter(), collections.Counter(), collections.Counter(); whole = []
for x, c, m in zip(kinds, calls, ("", "*")): x.__call__ = around(c, m)
ST.Stages.lap = lapped
for k in range(n):
    q.clear(); wait(); t0 = now(); ref = event(); ref.record(); frame(2 * k, 300 + k); end = event(); end.record(); wait(); whole.append(ref.elapsed_time(end))
    last, before, of = 0., "begin", []
    for a, h, h1, e0, e1 in q:
        if a[0] == "|":
            for x in of: idle[a[2:]] += x[0]; busy[a[2:]] += x[1]; unknown[a[2:]] += x[2]
            of = []; continue
        s0, s1, sent = ref.elapsed_time(e0), ref.elapsed_time(e1), 1e3 * (h - t0)
        late = max(0., min(s0, sent) - last) if sent > last else 0.                          # the device had nothing to do from ``last`` until the host sent this (torch's own work in between counts as standing time only where the host came later)
        of.append((late, s1 - s0, max(0., s0 - last - late))); g = gaps[before, a]; g[0] += 1; g[1] += late; g[2] += s0 - last; last, before = max(last, s1), a
    for x in of: idle["end"] += x[0]; busy["end"] += x[1]; unknown["end"] += x[2]
    idle["after"] += whole[-1] - last
print("with events %.2f ms" % np.median(whole)); print("ms a frame by stage: own kernels / host late at most / torch or waiting in between")
for a in busy: print(f"  {a:10s} {busy[a] / n:6.2f} {idle[a] / n:6.2f} {unknown[a] / n:6.2f}")
print("  after the last kernel %.2f; sums %.2f %.2f %.2f" % (idle["after"] / n, sum(busy.values()) / n, (sum(idle.values()) - idle["after"]) / n, sum(unknown.values()) / n))
for (a, b), (c, x, y) in sorted(gaps.items(), key=lambda v: -v[1][1])[:36]: print(f"   {x / n:5.2f} ms late, {y / n:5.2f} between: {a} > {b} ({c / n:.1f})")
sys.stdout.flush(); os._exit(0)
