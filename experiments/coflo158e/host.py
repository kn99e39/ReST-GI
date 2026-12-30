"""host.py ship|dining [NET]: what the host does at the beginning of a frame, before it sends the first kernel off (cProfile over 60 frames; the first launch ends the interval)"""
import cProfile, io, os, pstats, sys, time
what = sys.argv[1]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[2]); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.physical import cuda_kernel as CK, ray_kernel as RK
wait, now = torch.cuda.synchronize, time.perf_counter
def frame(k, seed): put(k); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(70): frame(k, k)
class Stop(Exception): pass
call = CK.Kernel.__call__; t = []; first = [None]
def spy(self, *a):
    if first[0] is None: first[0] = now()
    return call(self, *a)
CK.Kernel.__call__ = spy
for k in range(60): wait(); first[0] = None; a = now(); put(k); b = now(); r.update(view=dict(spp=4, seed=k)); t.append((b - a, first[0] - a)); r.image(4, k)
print("place %.3f ms, until the first kernel is sent off %.3f ms" % tuple(1e3 * np.median(np.array(t), 0)))
p = cProfile.Profile()
def halt(self, *a): p.disable(); CK.Kernel.__call__ = call; return call(self, *a)
for k in range(60): wait(); CK.Kernel.__call__ = halt; p.enable(); put(k); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
o = io.StringIO(); q = pstats.Stats(p, stream=o); q.sort_stats("cumulative").print_stats(34); print(o.getvalue().replace("C:\\Projects\\ReST-GI", "")[:6000]); sys.stdout.flush(); os._exit(0)
