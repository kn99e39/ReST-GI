"""Adjoint smooth dielectric camera continuation shared by response variants."""

import torch

from ..materials.microfacet import smooth_interact


class Exits:
    def __init__(self, prototype):
        self.prototype = prototype
        self.P, self.w, self.tag, self.sid, self.plen = [], [], [], [], []
        self.thr = {}

    def add(self, P, w, tag, sid, plen, thr):
        self.P.append(P); self.w.append(w); self.sid.append(sid); self.plen.append(plen)
        self.tag.append(torch.full((P.shape[0],), tag, dtype=torch.long, device=P.device))
        for a, t in thr.items():
            self.thr.setdefault(a, []).append(t)

    def cat(self):
        if not self.P:
            z = self.prototype.new_zeros((0, 3))
            return z, z, torch.zeros(0, dtype=torch.long, device=z.device), torch.zeros(0, dtype=torch.long, device=z.device), z[:, 0], {}
        return (torch.cat(self.P), torch.cat(self.w), torch.cat(self.tag), torch.cat(self.sid), torch.cat(self.plen),
                {a: torch.cat(v) for a, v in self.thr.items()})


def smooth_chain(dom, Ks, ol, dl, ord_max=64, stop=1e-9):
    """Smooth interfaces: one analytic chain (directions from the first response, physical kinematics) and every arm's weights on it.
    Ks: {arm: response}. Returns (Exits, truncated {arm: [3]}, invocations {arm: int})."""
    sig = dom.sigma_a[None, :]
    names = list(Ks)
    k0 = Ks[names[0]]
    calls = {a: 0 for a in names}
    hit, t, f = dom.enter(ol, dl)
    assert bool(hit.all()), 'domain-first camera samples must enter the domain'
    P = ol + t[:, None] * dl
    n = dom.normal(P, f)
    sid = torch.arange(P.shape[0], device=ol.device)
    w_r, _, w_t, _, _ = k0.interact(dl, n, False, None)
    _, _, Fe = smooth_interact(dl, n, False, dom.ior)
    imp = (1.0 - Fe)[:, None] * torch.ones((1, 3), dtype=ol.dtype, device=ol.device)      # stopping importance: physical chain throughput (arm-independent)
    ex = Exits(ol)
    thr_r, thr = {}, {}
    for a, K in Ks.items():
        _, tr, _, _, _ = K.interact(dl, n, False, None)
        tt = K.interact(-w_t, n, True, None)[3]
        calls[a] += 2 * P.shape[0]
        thr_r[a] = tr[:, None].expand(-1, 3).clone()
        thr[a] = tt[:, None].expand(-1, 3).clone()
    plen = torch.zeros_like(t)
    ex.add(P, w_r, 0, sid, plen, thr_r)
    Pc, D = P, w_t
    trunc = {a: torch.zeros(3, dtype=ol.dtype, device=ol.device) for a in names}
    for k in range(ord_max):
        live = imp.max(1).values > stop
        for a in names:
            trunc[a] += thr[a][~live].sum(0)
        if not bool(live.any()):
            break
        Pc, D, sid, plen, imp = Pc[live], D[live], sid[live], plen[live], imp[live]
        thr = {a: v[live] for a, v in thr.items()}
        t2, f2 = dom.leave(Pc, D)
        ok = torch.isfinite(t2)                     # degenerate interior chord (corner / edge): reported as truncated, as in rough_excursion
        if not bool(ok.all()):
            for a in names:
                trunc[a] += thr[a][~ok].sum(0)
            Pc, D, sid, plen, imp, t2, f2 = Pc[ok], D[ok], sid[ok], plen[ok], imp[ok], t2[ok], f2[ok]
            thr = {a: v[ok] for a, v in thr.items()}
        att = torch.exp(-sig * t2[:, None])
        P2 = Pc + t2[:, None] * D
        n2 = dom.normal(P2, f2, D)
        w_rf, _, w_tr, _, tir = k0.interact(D, n2, True, None)
        _, _, Fi = smooth_interact(D, n2, True, dom.ior)
        imp = imp * att * Fi[:, None]
        plen = plen + t2
        thr_x, nthr = {}, {}
        for a, K in Ks.items():
            _, wt_rf, _, _, _ = K.interact(D, n2, True, None)
            wt_tr = K.interact(-w_tr, n2, False, None)[3]
            wt_tr = torch.where(tir, torch.zeros_like(wt_tr), wt_tr)
            calls[a] += 2 * P2.shape[0]
            v = thr[a] * att
            thr_x[a] = v * wt_tr[:, None]
            nthr[a] = v * wt_rf[:, None]
        ex.add(P2, w_tr, 1 + min(k, 2), sid, plen, thr_x)
        thr = nthr
        Pc, D = P2, w_rf
    else:
        for a in names:
            trunc[a] += thr[a].sum(0)
    return ex, trunc, calls
