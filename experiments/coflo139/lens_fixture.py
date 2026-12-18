"""Frozen WL130B lens geometry adapter, using the canonical convex-domain and port APIs."""

import math

import numpy as np
import torch

from coflo.geometry.convex import Domain, _roots, dot, normalize
from coflo.geometry.ports import Face, Ports

DT = torch.float64
R_CURV, R_AP, EDGE = 0.42, 0.20, 0.01
NR, NS, NSEG = 4, 8, 384
HALF = R_CURV - math.sqrt(R_CURV ** 2 - R_AP ** 2) + EDGE / 2
COS_TMAX = math.sqrt(R_CURV ** 2 - R_AP ** 2) / R_CURV
CAP_AREA = 2 * math.pi * R_CURV ** 2 * (1 - COS_TMAX)


def as_double(value, device):
    return torch.as_tensor(value, dtype=DT, device=device)


def rim_planes():
    j = np.arange(NSEG)
    phm = -math.pi + 2 * math.pi * (j + 0.5) / NSEG
    n = np.stack([np.cos(phm), np.zeros(NSEG), np.sin(phm)], 1)
    return n, np.full(NSEG, R_AP * math.cos(math.pi / NSEG))


def rim_vertices():
    ph = -math.pi + 2 * math.pi * np.arange(NSEG) / NSEG
    return np.stack([R_AP * np.cos(ph), np.zeros(NSEG), R_AP * np.sin(ph)], 1)


class LensDomain(Domain):
    def __init__(self, device):
        ct = (0.0, HALF - R_CURV, 0.0); cb = (0.0, -(HALF - R_CURV), 0.0)
        n, d = rim_planes()
        cons = [('ball', ct, R_CURV), ('ball', cb, R_CURV)] + [('plane', n[j], float(d[j])) for j in range(NSEG)]
        super().__init__('LENS', cons, faces=['top', 'bottom'] + [f'rim{j}' for j in range(NSEG)], device=device)
        self.A = as_double(n, device); self.b = as_double(d, device)
        self.balls = [(self.cons[0][1], self.cons[0][2]), (self.cons[1][1], self.cons[1][2])]

    def bounds(self, o, d):
        lo, hi = [], []
        for a, r in self.balls:
            q = o - a
            l, h = _roots(torch.ones_like(q[:, 0]), dot(q, d), dot(q, q) - r * r)
            lo.append(l[:, None]); hi.append(h[:, None])
        nd = d @ self.A.T; no = o @ self.A.T
        b = self.b[None, :]
        tt = (b - no) / torch.where(nd != 0, nd, torch.ones_like(nd))
        inside = no <= b
        inf = torch.full_like(tt, math.inf)
        l = torch.where(nd < 0, tt, torch.where(nd > 0, -inf, torch.where(inside, -inf, inf)))
        h = torch.where(nd > 0, tt, torch.where(nd < 0, inf, torch.where(inside, inf, -inf)))
        return torch.cat(lo + [l], 1), torch.cat(hi + [h], 1)

    # enter / leave / inside are row-wise in the rays: evaluated in chunks of CH rays (the [N, 386] constraint tables of a 4.2 M-ray
    # camera half do not fit the 16 GB card); identical results to the unchunked base-class formulas.
    CH = 131072

    def enter(self, o, d):
        if o.shape[0] <= self.CH:
            return super().enter(o, d)
        parts = [super(LensDomain, self).enter(o[i:i + self.CH], d[i:i + self.CH]) for i in range(0, o.shape[0], self.CH)]
        return tuple(torch.cat([p[k] for p in parts]) for k in range(3))

    def leave(self, o, d):
        if o.shape[0] <= self.CH:
            return super().leave(o, d)
        parts = [super(LensDomain, self).leave(o[i:i + self.CH], d[i:i + self.CH]) for i in range(0, o.shape[0], self.CH)]
        return tuple(torch.cat([p[k] for p in parts]) for k in range(2))

    def normal(self, p, f):
        n = torch.zeros_like(p)
        for i, (a, r) in enumerate(self.balls):
            m = f == i
            if m.any():
                n[m] = p[m] - a
        m = f >= 2
        if m.any():
            n[m] = self.A[f[m] - 2]
        return normalize(n)

    def inside(self, p, tol=1e-9):
        ok = torch.ones_like(p[:, 0], dtype=torch.bool)
        for a, r in self.balls:
            ok &= dot(p - a, p - a) <= (r + tol) ** 2
        if p.shape[0] == 0:
            return ok
        rim = torch.cat([((p[i:i + self.CH] @ self.A.T) <= self.b[None, :] + tol).all(1) for i in range(0, p.shape[0], self.CH)])
        return ok & rim


class CapFace:
    """Spherical cap face (lens-local): u in [0, 1] -> azimuth -pi + 2 pi u, v in [0, 1] -> (1 - cos theta) / (1 - cos theta_max)
    (area-uniform); NS x NR patches (patch id iu + NS iv)."""

    def __init__(self, top, device):
        self.kind = 'cap'; self.top = top
        self.nu, self.nv = NS, NR
        self.sgn = 1.0 if top else -1.0
        self.c = as_double((0.0, self.sgn * (HALF - R_CURV), 0.0), device)

    @property
    def npatch(self):
        return self.nu * self.nv

    def point(self, u, v):
        ph = -math.pi + 2 * math.pi * u
        ct = 1.0 - v * (1.0 - COS_TMAX); st = torch.sqrt(torch.clamp(1 - ct * ct, min=0.0))
        n = torch.stack([st * torch.cos(ph), self.sgn * ct, st * torch.sin(ph)], -1)
        return self.c + R_CURV * n

    def uv(self, Pt):
        n = (Pt - self.c) / R_CURV
        ct = (self.sgn * n[:, 1]).clamp(-1, 1)
        return (torch.atan2(n[:, 2], n[:, 0]) + math.pi) / (2 * math.pi), ((1 - ct) / (1 - COS_TMAX)).clamp(0, 1)

    def area(self):
        return CAP_AREA

    def ref_tangent(self, Pt, pid_local):
        iv = pid_local // self.nu; iu = pid_local % self.nu
        u = (iu.to(DT) + .5) / self.nu; v = (iv.to(DT) + .5) / self.nv
        nc = normalize(self.point(u, v) - self.c)
        ax = torch.eye(3, dtype=DT, device=Pt.device)[nc.abs().argmin(1)]
        return normalize(ax - nc * (ax * nc).sum(-1, keepdim=True))


class LensPorts(Ports):
    def __init__(self, dom):
        self.dom = dom
        device = dom.sigma_a.device
        V = rim_vertices(); y0 = -EDGE / 2
        rim = [Face('rect', 1, 1, device=device, O=[V[j, 0], y0, V[j, 2]], E1=(V[(j + 1) % NSEG] - V[j]).tolist(), E2=[0.0, EDGE, 0.0])
               for j in range(NSEG)]
        self.faces = [CapFace(True, device), CapFace(False, device)] + rim
        assert len(self.faces) == len(dom.cons)
        self.base = np.cumsum([0] + [f.npatch for f in self.faces]).tolist()
        self.NP = self.base[-1]
        self.face_area = [f.area() for f in self.faces]
        self.area = float(sum(self.face_area))
        self.RO = as_double(np.stack([np.asarray(V[j], float) + [0, y0, 0] for j in range(NSEG)]), device)
        self.RE1 = as_double(np.stack([V[(j + 1) % NSEG] - V[j] for j in range(NSEG)]), device)
        self.RE2 = as_double([0.0, EDGE, 0.0], device)

    def locate(self, Pt, f):
        pid = torch.zeros_like(f); up = torch.zeros_like(Pt[:, 0]); vp = torch.zeros_like(Pt[:, 0])
        for i in (0, 1):
            m = f == i
            if m.any():
                fc = self.faces[i]
                u, v = fc.uv(Pt[m]); u = u.clamp(0, 1 - 1e-12); v = v.clamp(0, 1 - 1e-12)
                iu = torch.floor(u * fc.nu).long(); iv = torch.floor(v * fc.nv).long()
                pid[m] = self.base[i] + iu + fc.nu * iv
                up[m] = u * fc.nu - iu; vp[m] = v * fc.nv - iv
        m = f >= 2
        if m.any():
            j = f[m] - 2
            q = Pt[m] - self.RO[j]; e1 = self.RE1[j]
            up[m] = (dot(q, e1) / dot(e1, e1)).clamp(0, 1 - 1e-12)
            vp[m] = (q @ self.RE2 / float(self.RE2 @ self.RE2)).clamp(0, 1 - 1e-12)
            pid[m] = self.base[2] + j
        return pid, up, vp

    def frame(self, Pt, f, pid):
        n = self.dom.normal(Pt, f)
        t = torch.zeros_like(Pt)
        for i in (0, 1):
            m = f == i
            if m.any():
                t[m] = self.faces[i].ref_tangent(Pt[m], pid[m] - self.base[i])
        m = f >= 2
        if m.any():
            t[m] = self.RE1[f[m] - 2]
        t = normalize(t - n * dot(t, n)[:, None])
        return t, torch.cross(n, t, dim=-1), n

    def sample_boundary(self, n, gen):
        A = np.asarray([self.face_area[0], self.face_area[1], sum(self.face_area[2:])]); cdf = np.cumsum(A / A.sum())
        u = torch.rand((n, 4), generator=gen, dtype=DT, device=self.dom.sigma_a.device)
        grp = torch.as_tensor(np.searchsorted(cdf, u[:, 0].cpu().numpy(), side='right'), device=self.dom.sigma_a.device).clamp(max=2)
        Pt = torch.zeros((n, 3), dtype=DT, device=self.dom.sigma_a.device); fi = torch.zeros(n, dtype=torch.long, device=self.dom.sigma_a.device)
        for i in (0, 1):
            m = grp == i
            if m.any():
                Pt[m] = self.faces[i].point(u[m, 1], u[m, 2]); fi[m] = i
        m = grp == 2
        if m.any():
            j = torch.clamp(torch.floor(u[m, 3] * NSEG).long(), max=NSEG - 1)      # equal facet areas
            Pt[m] = self.RO[j] + u[m, 1][:, None] * self.RE1[j] + u[m, 2][:, None] * self.RE2[None, :]
            fi[m] = 2 + j
        return Pt, fi
