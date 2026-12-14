"""WL130B scene adapters for the WL130 / WL130A optical transport stack (experiment-local; the WL128 / WL130 / WL130A modules are
imported unchanged and used through scene130a's process-local wrappers).

Sphere workloads: the WL130 SPH fixture IS the WL119A sphere S (D01 room, smooth dielectric ball R_SPH = 0.30 m at FIX_SPHERE_C,
IOR 1.5; spherical area light radius R_LIGHT = 0.15 m, radiance 60): scene130a.Scene(<wl>, 'SPH', 'plain', [the historical light]).

Lens workloads (minimal geometry compatibility adapter; only the existing optical-domain contract is used):
  LensDomain   optics128.Domain with the constraint kinds the WL128 contract defines (a convex intersection of balls and half-spaces):
               the two cap balls of lens_b (radius R_CURV, centres (0, +-(HALF - R_CURV), 0) in lens-local coordinates) and the
               MESH_SEG = 384 rim half-spaces of the historical lens mesh (lens_b.mesh: the rim of the PLY is the 384-gon prism whose
               vertices lie on the radius-R_AP circle at azimuths -pi + 2 pi j / 384; facet j's outward normal is at the mid-azimuth,
               offset R_AP cos(pi / 384)). The caps are the analytic surfaces the historical flat-shaded mesh approximates (facet tilt
               <= 0.27 deg); the correspondence is measured, not assumed (tests130b: ray hits; analysis: through-lens landing points
               against tracer_b.through_floor on the PLY). bounds() / normal() / inside() evaluate the 384 half-spaces in one batched
               operation; they equal the base Domain implementation (tests130b).
  LensPorts    ports128.Ports with the lens faces (face order = constraint order): two spherical caps (CapFace: NS = 8 azimuth sectors x
               NR = 4 equal-area rings, the historical L72 cap layout) and 384 rim facets ('rect', one patch each). Only boundary
               sampling (atoms) and exit-state addressing (diagnostic exit histogram) use the ports.
The WL130 response (PhysK, LearnK) depends on (cos_i, side, IOR) only (response130 docstring): the frozen C2 SMOOTH checkpoints apply
to any smooth IOR-1.5 interface; nothing is retrained.
"""
import math, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_cam130a'))
sys.path.insert(0, str(HERE.parent / 'ecro_d01b'))
sys.path.insert(0, str(HERE))
import scene130a as SC  # noqa: E402  (imports common130 / optics128 / scene128 / couple130 / render128 unchanged)
import lens_b as LB  # noqa: E402  (numpy-only lens geometry of WL119B)
import ports128 as P  # noqa: E402

O, S, G, C = SC.O, SC.S, SC.G, SC.C
DT, DEV = O.DT, O.DEV
NSEG = LB.MESH_SEG


# ------------------------------------------------------------------------------------------------ lens domain
def rim_planes():
    j = np.arange(NSEG)
    phm = -math.pi + 2 * math.pi * (j + 0.5) / NSEG
    n = np.stack([np.cos(phm), np.zeros(NSEG), np.sin(phm)], 1)
    return n, np.full(NSEG, LB.R_AP * math.cos(math.pi / NSEG))


def rim_vertices():
    ph = -math.pi + 2 * math.pi * np.arange(NSEG) / NSEG
    return np.stack([LB.R_AP * np.cos(ph), np.zeros(NSEG), LB.R_AP * np.sin(ph)], 1)


class LensDomain(O.Domain):
    def __init__(self):
        ct = (0.0, LB.HALF - LB.R_CURV, 0.0); cb = (0.0, -(LB.HALF - LB.R_CURV), 0.0)
        n, d = rim_planes()
        cons = [('ball', ct, LB.R_CURV), ('ball', cb, LB.R_CURV)] + [('plane', n[j], float(d[j])) for j in range(NSEG)]
        super().__init__('LENS', cons, faces=['top', 'bottom'] + [f'rim{j}' for j in range(NSEG)])
        self.A = O.t3(n); self.b = O.t3(d)
        self.balls = [(self.cons[0][1], self.cons[0][2]), (self.cons[1][1], self.cons[1][2])]

    def bounds(self, o, d):
        lo, hi = [], []
        for a, r in self.balls:
            q = o - a
            l, h = G._roots(torch.ones_like(q[:, 0]), O.dot(q, d), O.dot(q, q) - r * r)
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
        return O.normalize(n)

    def inside(self, p, tol=1e-9):
        ok = torch.ones_like(p[:, 0], dtype=torch.bool)
        for a, r in self.balls:
            ok &= O.dot(p - a, p - a) <= (r + tol) ** 2
        if p.shape[0] == 0:
            return ok
        rim = torch.cat([((p[i:i + self.CH] @ self.A.T) <= self.b[None, :] + tol).all(1) for i in range(0, p.shape[0], self.CH)])
        return ok & rim


# ------------------------------------------------------------------------------------------------ lens ports
class CapFace:
    """Spherical cap face (lens-local): u in [0, 1] -> azimuth -pi + 2 pi u, v in [0, 1] -> (1 - cos theta) / (1 - cos theta_max)
    (area-uniform); NS x NR patches (patch id iu + NS iv)."""

    def __init__(self, top):
        self.kind = 'cap'; self.top = top
        self.nu, self.nv = LB.NS, LB.NR
        self.sgn = 1.0 if top else -1.0
        self.c = O.t3((0.0, self.sgn * (LB.HALF - LB.R_CURV), 0.0))

    @property
    def npatch(self):
        return self.nu * self.nv

    def point(self, u, v):
        ph = -math.pi + 2 * math.pi * u
        ct = 1.0 - v * (1.0 - LB.COS_TMAX); st = torch.sqrt(torch.clamp(1 - ct * ct, min=0.0))
        n = torch.stack([st * torch.cos(ph), self.sgn * ct, st * torch.sin(ph)], -1)
        return self.c + LB.R_CURV * n

    def uv(self, Pt):
        n = (Pt - self.c) / LB.R_CURV
        ct = (self.sgn * n[:, 1]).clamp(-1, 1)
        return (torch.atan2(n[:, 2], n[:, 0]) + math.pi) / (2 * math.pi), ((1 - ct) / (1 - LB.COS_TMAX)).clamp(0, 1)

    def area(self):
        return LB.CAP_AREA

    def ref_tangent(self, Pt, pid_local):
        iv = pid_local // self.nu; iu = pid_local % self.nu
        u = (iu.to(DT) + .5) / self.nu; v = (iv.to(DT) + .5) / self.nv
        nc = O.normalize(self.point(u, v) - self.c)
        ax = torch.eye(3, dtype=DT, device=Pt.device)[nc.abs().argmin(1)]
        return O.normalize(ax - nc * (ax * nc).sum(-1, keepdim=True))


class LensPorts(P.Ports):
    def __init__(self, dom):
        self.dom = dom
        V = rim_vertices(); y0 = -LB.EDGE / 2
        rim = [P.Face('rect', 1, 1, O=[V[j, 0], y0, V[j, 2]], E1=(V[(j + 1) % NSEG] - V[j]).tolist(), E2=[0.0, LB.EDGE, 0.0])
               for j in range(NSEG)]
        self.faces = [CapFace(True), CapFace(False)] + rim
        assert len(self.faces) == len(dom.cons)
        self.base = np.cumsum([0] + [f.npatch for f in self.faces]).tolist()
        self.NP = self.base[-1]
        self.face_area = [f.area() for f in self.faces]
        self.area = float(sum(self.face_area))
        self.RO = O.t3(np.stack([np.asarray(V[j], float) + [0, y0, 0] for j in range(NSEG)]))
        self.RE1 = O.t3(np.stack([V[(j + 1) % NSEG] - V[j] for j in range(NSEG)]))
        self.RE2 = O.t3([0.0, LB.EDGE, 0.0])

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
            up[m] = (O.dot(q, e1) / O.dot(e1, e1)).clamp(0, 1 - 1e-12)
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
        t = O.normalize(t - n * O.dot(t, n)[:, None])
        return t, torch.cross(n, t, dim=-1), n

    def sample_boundary(self, n, gen):
        A = np.asarray([self.face_area[0], self.face_area[1], sum(self.face_area[2:])]); cdf = np.cumsum(A / A.sum())
        u = torch.rand((n, 4), generator=gen, dtype=DT, device=DEV)
        grp = torch.as_tensor(np.searchsorted(cdf, u[:, 0].cpu().numpy(), side='right'), device=DEV).clamp(max=2)
        Pt = torch.zeros((n, 3), dtype=DT, device=DEV); fi = torch.zeros(n, dtype=torch.long, device=DEV)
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


class LensPlacement(S.Placement):
    def __init__(self, c=LB.LENS_C):
        self.name, self.dom, self.rigid = 'LENS', LensDomain(), O.Rigid(None, c)
        self.ports = LensPorts(self.dom)


class LensScene:
    """scene130a.Scene interface for the lens (plain D01 room, no texture)."""

    def __init__(self, name, lights):
        self.name, self.fx, self.room, self.lights, self.moved = name, 'LENS', 'plain', lights, False
        self.pl = LensPlacement()
        self.tex = None

    def ident(self):
        return {'name': self.name, 'fixture': self.fx, 'room': self.room, 'lights': self.lights, 'placement': self.pl.ident()}

    def emitting(self):
        return [k for k, l in enumerate(self.lights) if max(l['L']) > 0]


def scene_for(wl, cfg):
    lt = SC.light(cfg['lights'][0]['pos'], cfg['lights'][0]['L'])
    if cfg['object']['shape'] == 'sphere':
        assert np.allclose(cfg['object']['c'], C.FIX_SPHERE_C) and cfg['object']['kind'] == 'diel'
        return SC.Scene(wl, 'SPH', 'plain', [lt])
    assert cfg['object']['shape'] == 'lens' and np.allclose(cfg['object']['c'], LB.LENS_C) and cfg['object']['kind'] == 'diel'
    return LensScene(wl, [lt])


def register_camera(wl, cam):
    """Register the workload's camera dict under a name in common_d01.CAMERAS (process-local) for render128.cam_frame."""
    key = f'WL130B_{wl}'
    C.CAMERAS[key] = {'o': [float(x) for x in cam['o']], 't': [float(x) for x in cam['t']], 'fov': float(cam['fov'])}
    return key
