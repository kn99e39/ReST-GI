"""Object-local convex domains and exact boundary intersections."""

import math

import numpy as np
import torch


EPS = 1e-9


def dot(a, b):
    return (a * b).sum(-1)


def normalize(v):
    return v / torch.linalg.norm(v, dim=-1, keepdim=True)


def onb(n):
    """Orthonormal tangents (t, b) of unit vectors n [k, 3] (Duff et al. 2017)."""
    sgn = torch.where(n[:, 2] >= 0, 1.0, -1.0).to(n.dtype)
    a = -1.0 / (sgn + n[:, 2]); b = n[:, 0] * n[:, 1] * a
    t = torch.stack([1.0 + sgn * n[:, 0] ** 2 * a, sgn * b, -sgn * n[:, 0]], -1)
    bb = torch.stack([b, sgn + n[:, 1] ** 2 * a, -n[:, 1]], -1)
    return t, bb


def _roots(a, b, c0):
    """Sorted real roots (lo, hi) of a t^2 + 2 b t + c0 = 0 (a >= 0); none -> (inf, -inf)."""
    disc = b * b - a * c0
    ok = disc >= 0
    q = -(b + torch.copysign(torch.sqrt(torch.clamp(disc, min=0.0)), b))
    t1 = q / torch.where(a > 0, a, torch.ones_like(a))
    t2 = torch.where(q != 0, c0 / torch.where(q != 0, q, torch.ones_like(q)), torch.zeros_like(q))
    lo, hi = torch.minimum(t1, t2), torch.maximum(t1, t2)
    inf = torch.full_like(lo, math.inf)
    return torch.where(ok, lo, inf), torch.where(ok, hi, -inf)


def cosine_dir(n, u1, u2):
    t, b = onb(n)
    r = torch.sqrt(u1); ph = 2 * math.pi * u2
    z = torch.sqrt(torch.clamp(1 - u1, min=0.0))
    return normalize(t * (r * torch.cos(ph))[:, None] + b * (r * torch.sin(ph))[:, None] + n * z[:, None])


def vdot(x, a):
    """x [..., 3] . a [3] elementwise (float64 GEMV runs on emulated tensor-core kernels on GeForce cards and dominated profiles)."""
    return x[..., 0] * a[0] + x[..., 1] * a[1] + x[..., 2] * a[2]


def mat3(x, M):
    """x [..., 3] @ M [3, 3] elementwise."""
    return x[..., 0:1] * M[0] + x[..., 1:2] * M[1] + x[..., 2:3] * M[2]


def rot_y(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


class Rigid:
    def __init__(self, R=None, t=(0, 0, 0), *, device=None):
        self.R = np.eye(3) if R is None else np.asarray(R, np.float64)
        self.t = np.asarray(t, np.float64)
        self.Rt = torch.as_tensor(self.R, device=device)
        self.tt = torch.as_tensor(self.t, device=device)
        self.RtT = self.Rt.T.contiguous()

    def to_world_p(self, p):
        return mat3(p, self.RtT) + self.tt

    def to_world_d(self, d):
        return mat3(d, self.RtT)

    def to_local_p(self, p):
        return mat3(p - self.tt, self.Rt)

    def to_local_d(self, d):
        return mat3(d, self.Rt)

    def ident(self):
        return {'R': self.R.round(12).tolist(), 't': self.t.round(12).tolist()}


class Domain:
    """Convex dielectric optical domain in object-local coordinates."""

    def __init__(self, name, cons, ior=1.5, sigma_a=(0.0, 0.0, 0.0), alpha=0.0, faces=None, *, device=None):
        self.name = name
        self.cons = []
        for k, a, b in cons:
            if k == 'plane':
                n = np.asarray(a, np.float64); n = n / np.linalg.norm(n)
                self.cons.append(('plane', torch.as_tensor(n, device=device), float(b)))
            else:
                self.cons.append(('ball', torch.as_tensor(a, dtype=torch.float64, device=device), float(b)))
        self.ior = float(ior)
        self.sigma_a = torch.as_tensor(sigma_a, dtype=torch.float64, device=device)
        self.alpha = float(alpha)
        self.faces = faces or [f'f{i}' for i in range(len(cons))]
        self.media = {'outside': {'name': 'air', 'ior': 1.0, 'sigma_a': [0.0] * 3},
                      'inside': {'name': f'{name}_glass', 'ior': self.ior, 'sigma_a': [float(v) for v in sigma_a]}}

    def ident(self):
        return {'name': self.name, 'ior': self.ior, 'sigma_a': self.sigma_a.tolist(), 'alpha': self.alpha,
                'cons': [(k, a.tolist(), b) for k, a, b in self.cons], 'faces': self.faces, 'media': self.media}

    def bounds(self, o, d):
        lo, hi = [], []
        inf = torch.full_like(o[:, 0], math.inf)
        for k, a, b in self.cons:
            if k == 'plane':
                nd = vdot(d, a); no = vdot(o, a)
                tt = (b - no) / torch.where(nd != 0, nd, torch.ones_like(nd))
                inside = no <= b
                l = torch.where(nd < 0, tt, torch.where(nd > 0, -inf, torch.where(inside, -inf, inf)))
                h = torch.where(nd > 0, tt, torch.where(nd < 0, inf, torch.where(inside, inf, -inf)))
            else:
                q = o - a
                l, h = _roots(torch.ones_like(q[:, 0]), dot(q, d), dot(q, q) - b * b)
            lo.append(l); hi.append(h)
        return torch.stack(lo, 1), torch.stack(hi, 1)

    def enter(self, o, d):
        """First entry of rays from outside: (hit mask, t, face)."""
        lo, hi = self.bounds(o, d)
        t, f = lo.max(1)
        return torch.isfinite(t) & (t > EPS) & (t < hi.min(1).values), t, f

    def leave(self, o, d):
        """Exit of rays travelling inside from a boundary point: (t, face)."""
        _, hi = self.bounds(o, d)
        hi = torch.where(hi > 1e-7, hi, torch.full_like(hi, math.inf))
        t, f = hi.min(1)
        return t, f

    def normal(self, p, f, d=None):
        """Outward unit normal (d, the arriving direction, matters for coflo.geometry.mesh_domain only)."""
        n = torch.zeros_like(p)
        for i, (k, a, b) in enumerate(self.cons):
            m = f == i
            if m.any():
                n[m] = a.expand(int(m.sum()), 3) if k == 'plane' else p[m] - a
        return normalize(n)

    def inside(self, p, tol=1e-9):
        ok = torch.ones_like(p[:, 0], dtype=torch.bool)
        for k, a, b in self.cons:
            ok &= (vdot(p, a) <= b + tol) if k == 'plane' else (dot(p - a, p - a) <= (b + tol) ** 2)
        return ok
