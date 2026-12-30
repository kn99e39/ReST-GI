"""factors.py ship|dining NET: the learned factors a frame makes again: how many patches, how many of them get no light (all moments zero), how many of their bins; and the awaited time of each part of KeptFactors"""
import os, sys, time
what, net = sys.argv[1:3]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=net); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.transport import kept_factors as KF
wait, now = torch.cuda.synchronize, time.perf_counter
def frame(k, seed): put(k); r.update(view=dict(spp=4, seed=seed)); r.image(4, seed)
for k in range(60): frame(k, k)
parts, told, C = {}, [], KF.KeptFactors
def timed(owner, name):
    f = getattr(owner, name)
    def run(*a, **b): wait(); t = now(); o = f(*a, **b); wait(); parts.setdefault(name, []).append(1e3 * (now() - t)); return o
    setattr(owner, name, run)
incident, renew = C.incident, C._renew
def look(self, asked, order, many):
    flat = len(self.split.flat_patches); told.append([many, self._all[order[:many[0]]], self._all[order[flat:flat + many[1]]]]); return renew(self, asked, order, many)
def light(self, geometry, source, into=None):
    o = incident(self, geometry, source, into); m = source.moments.view(self.P, self.NB, -1); lit = (m != 0).any(2)
    f, g = told[-1][1:]; told[-1] = told[-1][0] + [int((~lit[f].any(1)).sum()), int((~lit[g].any(1)).sum()), float(lit[torch.cat((f, g))].float().mean()) if len(f) + len(g) else 0., float(lit.any(1).float().mean()), float(lit.float().mean())]; return o
C._renew, C.incident = look, light
for k in range(48): frame(k, k)
x = np.array(told[-48:], dtype=float)
g = r.factors if hasattr(r, "factors") else None
print("patches %d, flat %d, bins %d, K %d R %d RHO %d" % (g.P, len(g.split.flat_patches), g.NB, g.K, g.R, g.model.RHO))
print("made again a frame: flat %.0f, others %.0f; of these without any light: %.0f, %.0f; lit bins of theirs %.3f; lit patches of all %.3f, bins %.3f" % tuple(x.mean(0)))
C._renew, C.incident = renew, incident
timed(C, "_renew"); timed(C, "follow"); timed(C, "ahead"); timed(C, "incident"); timed(type(g.model), "tokens") if hasattr(type(g.model), "tokens") else None
for k in range(48): frame(k, k)
print({n: "%.2f ms x %.1f" % (sum(v) / 48, len(v) / 48) for n, v in parts.items()}, "(follow holds _renew, incident holds follow)")
print([(n, tuple(p.shape)) for n, p in g.model.named_parameters()][:40] if hasattr(g.model, "named_parameters") else type(g.model))
sys.stdout.flush(); os._exit(0)
