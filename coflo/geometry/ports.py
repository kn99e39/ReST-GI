"""Object-local boundary patches and directional bins."""

import math

import numpy as np
import torch

from .convex import dot, normalize, vdot

DT = torch.float64
NZ, NPHI = 4, 16
NB = NZ * NPHI
TWO_PI = 2 * math.pi


class Face:
    def __init__(self, kind, nu, nv, *, device=None, **k):
        self.kind, self.nu, self.nv = kind, nu, nv
        self.k = {a: (torch.as_tensor(b, dtype=DT, device=device) if isinstance(b, (list, tuple, np.ndarray)) else b) for a, b in k.items()}

    @property
    def npatch(self):
        return self.nu * self.nv

    def point(self, u, v):
        k = self.k
        if self.kind == 'rect':
            return k['O'] + u[:, None] * k['E1'] + v[:, None] * k['E2']
        if self.kind == 'tri':
            return k['A'] + u[:, None] * (k['B'] - k['A']) + (u * v)[:, None] * (k['C'] - k['B'])
        ph = -math.pi + TWO_PI * u; y = -1 + 2 * v; r = torch.sqrt(torch.clamp(1 - y * y, min=0.0))
        return k['r'] * torch.stack([r * torch.cos(ph), y, r * torch.sin(ph)], -1)

    def uv(self, P):
        k = self.k
        if self.kind == 'rect':
            q = P - k['O']
            return vdot(q, k['E1']) / float(k['E1'] @ k['E1']), vdot(q, k['E2']) / float(k['E2'] @ k['E2'])
        if self.kind == 'tri':
            a = k['B'] - k['A']; b = k['C'] - k['B']
            M = torch.stack([a, b], 1)                       # [3, 2]
            sol = torch.linalg.lstsq(M.expand(P.shape[0], 3, 2), (P - k['A'])[:, :, None]).solution[:, :, 0]
            u = sol[:, 0]; w = sol[:, 1]
            return u, torch.where(u > 1e-12, w / torch.where(u > 1e-12, u, torch.ones_like(u)), torch.zeros_like(u))
        n = P / k['r']
        return (torch.atan2(n[:, 2], n[:, 0]) + math.pi) / TWO_PI, (n[:, 1].clamp(-1, 1) + 1) / 2

    def area_density(self, u, v):
        """dA / (du dv)."""
        k = self.k
        if self.kind == 'rect':
            return torch.full_like(u, float(torch.linalg.norm(torch.cross(k['E1'], k['E2'], dim=0))))
        if self.kind == 'tri':
            return u * float(torch.linalg.norm(torch.cross(k['B'] - k['A'], k['C'] - k['B'], dim=0)))
        return torch.full_like(u, 4 * math.pi * k['r'] ** 2)

    def area(self):
        k = self.k
        if self.kind == 'rect':
            return float(torch.linalg.norm(torch.cross(k['E1'], k['E2'], dim=0)))
        if self.kind == 'tri':
            return 0.5 * float(torch.linalg.norm(torch.cross(k['B'] - k['A'], k['C'] - k['B'], dim=0)))
        return 4 * math.pi * k['r'] ** 2

    def ref_tangent(self, P, pid_local):
        k = self.k
        if self.kind == 'rect':
            return k['E1'].expand_as(P)
        if self.kind == 'tri':
            return (k['B'] - k['A']).expand_as(P)
        # sphere: D01 patch-centre tangent (axis of the smallest |n| component, orthogonalised)
        iz = pid_local // self.nu; ip = pid_local % self.nu
        zc = -1 + 2 * (iz.to(DT) + .5) / self.nv; ph = -math.pi + TWO_PI * (ip.to(DT) + .5) / self.nu
        r = torch.sqrt(1 - zc * zc)
        nc = torch.stack([r * torch.cos(ph), zc, r * torch.sin(ph)], -1)
        ax = torch.eye(3, dtype=DT, device=P.device)[nc.abs().argmin(1)]
        t = ax - nc * (ax * nc).sum(-1, keepdim=True)
        return normalize(t)


class Ports:
    """Port partition + lattice addressing of one optical domain."""

    def __init__(self, dom, faces):
        self.dom = dom
        self.faces = tuple(faces)
        assert len(self.faces) == len(dom.cons)
        self.base = np.cumsum([0] + [f.npatch for f in self.faces]).tolist()
        self.NP = self.base[-1]
        self.face_area = [f.area() for f in self.faces]
        self.area = float(sum(self.face_area))

    # ---------------------------------------------------------------- addressing
    def locate(self, P, f):
        """Boundary point -> (patch id, u_p, v_p) (patch-local coordinates in [0, 1])."""
        pid = torch.zeros_like(f); up = torch.zeros_like(P[:, 0]); vp = torch.zeros_like(P[:, 0])
        for i, fc in enumerate(self.faces):
            m = f == i
            if not m.any():
                continue
            u, v = fc.uv(P[m])
            u = u.clamp(0, 1 - 1e-12); v = v.clamp(0, 1 - 1e-12)
            iu = torch.floor(u * fc.nu).long(); iv = torch.floor(v * fc.nv).long()
            pid[m] = self.base[i] + iu + fc.nu * iv
            up[m] = u * fc.nu - iu; vp[m] = v * fc.nv - iv
        return pid, up, vp

    def face_of_patch(self, pid):
        return torch.as_tensor(np.searchsorted(np.asarray(self.base), pid.cpu().numpy(), side='right') - 1, device=pid.device)

    def frame(self, P, f, pid):
        """Local frame (t, b, n_out) at boundary points (actual local normal)."""
        n = self.dom.normal(P, f)
        t = torch.zeros_like(P)
        for i, fc in enumerate(self.faces):
            m = f == i
            if m.any():
                t[m] = fc.ref_tangent(P[m], pid[m] - self.base[i])
        t = normalize(t - n * dot(t, n)[:, None])
        b = torch.cross(n, t, dim=-1)
        return t, b, n

    def dir_coords(self, w, t, b, n, side):
        """Direction w (pointing away from the surface into the port's medium) -> (bin, zz, pp, cos). side +1 exterior, -1 interior."""
        z = side * dot(w, n)
        x = dot(w, t); y = side * dot(w, b)        # interior frame (t, -b, -n) keeps right-handedness
        z = z.clamp(0, 1)
        phf = (torch.atan2(y, x) + math.pi) / TWO_PI
        r = torch.clamp(torch.floor(z * NZ), 0, NZ - 1).long()
        p = torch.clamp(torch.floor(phf * NPHI), 0, NPHI - 1).long()
        zz = (z * NZ - r).clamp(0, 1); pp = (phf * NPHI - p).clamp(0, 1)
        return r * NPHI + p, zz, pp, z

    def coords(self, P, f, w, side):
        """Full port coordinates of boundary rays: (patch, bin, q[n, 4], cos)."""
        pid, up, vp = self.locate(P, f)
        t, b, n = self.frame(P, f, pid)
        bn, zz, pp, cz = self.dir_coords(w, t, b, n, side)
        return pid, bn, torch.stack([up, vp, zz, pp], -1), cz

    # ---------------------------------------------------------------- inverse: lattice / cell coordinates -> rays
    def rays(self, pid, bn, q, side):
        """(patch, bin, q) -> (point P, face f, direction w) with w pointing into the port's medium."""
        fi = self.face_of_patch(pid)
        P = torch.zeros((pid.shape[0], 3), dtype=DT, device=pid.device)
        for i, fc in enumerate(self.faces):
            m = fi == i
            if not m.any():
                continue
            loc = pid[m] - self.base[i]
            iu = (loc % fc.nu).to(DT); iv = (loc // fc.nu).to(DT)
            u = (iu + q[m, 0]) / fc.nu; v = (iv + q[m, 1]) / fc.nv
            P[m] = fc.point(u, v)
        t, b, n = self.frame(P, fi, pid)
        r = (bn // NPHI).to(DT); p = (bn % NPHI).to(DT)
        z = ((r + q[:, 2]) / NZ).clamp(0, 1)
        ph = (p + q[:, 3]) / NPHI * TWO_PI - math.pi
        s = torch.sqrt(torch.clamp(1 - z * z, min=0.0))
        w = t * (s * torch.cos(ph))[:, None] + side * b * (s * torch.sin(ph))[:, None] + side * n * z[:, None]
        return P, fi, normalize(w)

    # ---------------------------------------------------------------- boundary sampling
    def sample_boundary(self, n, gen):
        """Area-uniform boundary points: (P, face, pdf_area = 1 / total area)."""
        A = np.asarray(self.face_area); cdf = A / A.sum()
        u = torch.rand((n, 3), generator=gen, dtype=DT, device=self.dom.sigma_a.device)
        fi = torch.as_tensor(np.searchsorted(np.cumsum(cdf), u[:, 0].cpu().numpy(), side='right'), device=self.dom.sigma_a.device).clamp(max=len(A) - 1)
        P = torch.zeros((n, 3), dtype=DT, device=self.dom.sigma_a.device)
        for i, fc in enumerate(self.faces):
            m = fi == i
            k = int(m.sum())
            if not k:
                continue
            a, b = u[m, 1], u[m, 2]
            if fc.kind == 'tri':
                a = torch.sqrt(a)                            # area-uniform on the collapsed square (density u)
            P[m] = fc.point(a, b)
        return P, fi
