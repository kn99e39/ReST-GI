"""lanes.py ship|dining OUT.json [NET]: what a selective recomposition (B) could save on the present kernels: the frame when the launches of the couplings and responses have only the lanes that it would have left (the images are
wrong; only the time is asked). Shares as measured in worklog 161 and by the relation: senders whose light changed by more than 1 %: 12 %; links that are new or whose sender changed: a third; receivers: all, a half, a third"""
import json, os, sys, time
what = sys.argv[1]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[3]); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.physical import cuda_kernel as CK
now, wait = time.perf_counter, torch.cuda.synchronize; call = CK.Kernel.__call__
def frame(k, seed): put(k); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(70): frame(k, k)
FAR = dict(radiate=.12, rise=.3, cross_over=.36); NEAR = {n: .36 for n in ("apply", "apply_listed", "lie", "tally", "sort")}; TAKE = lambda f: {n: f for n in ("fall", "fall_directed", "spread")}; ANSWER = {n: .3 for n in ("flat_answers", "gather_lit", "evenly", "folded", "renewed", "leave", "put", "meet", "normalised")}
arms = dict(whole={}, far=FAR, far_and_near={**FAR, **NEAR}, receivers_too={**FAR, **NEAR, **TAKE(.5)}, responses_too={**FAR, **NEAR, **TAKE(.36), **ANSWER}, no_lanes={n: 1e-9 for n in {**FAR, **NEAR, **TAKE(1), **ANSWER}}, whole_again={}); rows = {}
for name, less in arms.items():
    CK.Kernel.__call__ = (lambda self, lanes, *a: call(self, max(1, int(lanes * less[self.name])) if self.name in less and lanes else lanes, *a)) if less else call
    t = []
    for k in range(-6, 48): put(k + 48); wait(); a = now(); put(k + 49); r.update(view=dict(spp=4, seed=k + 60)); r.image(4, k + 60); wait(); t.append(1e3 * (now() - a))
    rows[name] = float(np.median(t[6:])); print(f"{name:16s} {rows[name]:.2f} ms", flush=True)
json.dump(rows, open(sys.argv[2], "w")); sys.stdout.flush(); os._exit(0)
