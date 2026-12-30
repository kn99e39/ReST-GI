"""between.py ship|dining NET BEFORE AFTER [n]: what the host does between two kernels of a frame (the first launch of AFTER that follows BEFORE), by cProfile over 60 frames; BEFORE = begin: from the frame's begin"""
import cProfile, io, os, pstats, sys, time
what, net, A, B = sys.argv[1:5]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=net); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.physical import cuda_kernel as CK, ray_kernel as RK
wait, now = torch.cuda.synchronize, time.perf_counter
def frame(k, seed): put(k); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(70): frame(k, k)
for pair in zip(A.split(","), B.split(",")):
    a_, b_ = pair; kinds = [CK.Kernel, RK.RayKernel]; calls = [x.__call__ for x in kinds]; state = ["", 0.]; t = []; p = None
    def around(call, mark):
        def run(self, lanes, *a):
            name = self.name + mark
            if state[0] == "on" and name == b_:
                if p is not None: p.disable()
                t.append(now() - state[1]); state[0] = "done"
            o = call(self, lanes, *a)
            if state[0] != "done" and name == a_: begin()
            return o
        return run
    def begin():
        state[0], state[1] = "on", now()
        if p is not None: p.enable()
    for x, c, m in zip(kinds, calls, ("", "*")): x.__call__ = around(c, m)
    for prof in (None, cProfile.Profile()):
        p = prof; t.clear()
        for k in range(60):
            wait(); state[0] = ""
            if a_ == "begin": begin()
            frame(k, k)
            if p is not None: p.disable()
        print("%s > %s: %.3f ms%s" % (a_, b_, 1e3 * np.median(t), " with the profile" if p is not None else ""), flush=True)
    for x, c in zip(kinds, calls): x.__call__ = c
    o = io.StringIO(); q = pstats.Stats(p, stream=o); q.sort_stats("tottime").print_stats(16); q.sort_stats("cumulative").print_stats(int(sys.argv[5]) if len(sys.argv) > 5 else 30)
    print("\n".join(l for l in o.getvalue().replace("C:\\Projects\\ReST-GI", "").replace("C:\\Projects/ReST-GI", "").split("\n") if l.strip())[:9000])
sys.stdout.flush(); os._exit(0)
