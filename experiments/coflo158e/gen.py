"""gen.py: what the generator's stage of the Spaceship is made of: tokens, the matrices of all patches, c and a of n patches, the state from them; medians of 40, awaited"""
import os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from coflo.transport import kept_factors as KF
now, wait = time.perf_counter, torch.cuda.synchronize
s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update(); f = r.factors; T, many = {}, []
def timed(name, g):
    def run(*a, **k): wait(); t = now(); o = g(*a, **k); wait(); T.setdefault(name, []).append(1e3 * (now() - t)); return o
    return run
f.model.tokens = timed("tokens", f.model.tokens); inc, ren, giv = f.incident, f._renew, f._given_out
f.incident = timed("incident, whole", inc); f._given_out = timed("given_out", giv); f.modes.flat = timed("modes flat", f.modes.flat); f.modes.directed = timed("modes directed", f.modes.directed)
def renew(asked, order, n): wait(); t = now(); ren(asked, order, n); wait(); many.append((sum(n), 1e3 * (now() - t)))
f._renew = renew
for k in range(100): s.place(S.path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
print({n: (round(float(np.median(v[20:])), 3), round(len(v) / 100, 1)) for n, v in T.items()}); m = np.array(many[20:]); print("renewed: median %d mean %d; ms median %.2f mean %.2f" % (np.median(m[:, 0]), m[:, 0].mean(), np.median(m[:, 1]), m[:, 1].mean()))
for lo, hi in ((0, 1), (1, 100), (100, 256), (256, 600), (600, 1500), (1500, 5000)):
    on = (m[:, 0] >= lo) & (m[:, 0] < hi)
    if on.any(): print(f"  {lo:4d} to {hi}: {int(on.sum())} frames, {m[on, 0].mean():.0f} patches, {m[on, 1].mean():.2f} ms")
rel = r.coupling.rel; print("links", rel.held, "stood", rel.stood, "entries", rel.count); to = rel.links[:rel.held, 0].long(); un = r.chains.unread; print("links to unseen patches %.3f" % float(un[to].float().mean()), "unseen", int(un.sum()), "of", len(un))
print(f.model.config, sum(p.numel() for p in f.model.parameters())); os._exit(0)
