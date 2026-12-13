"""WL128 boundary ports: patches, local frames, ECRO bins and within-cell lattices on an optical domain's boundary (object-local).

Contract:
  * Every boundary face has a parameterisation (u, v) in [0, 1]^2 and a grid of patches (the optical domain's port partition).
    Sphere: D01 / ECRO equal-area lat-long, 8 (phi) x 4 (y = cos) patches about +y, patch id iphi + 8 iz (common_d01 convention).
    Rectangles: corner + two edges. Triangles (prism caps): collapsed square P = A + u (B - A) + u v (C - B).
  * Local frame at a boundary point: the actual local normal; the tangent is the face reference tangent (rectangles: edge 1;
    triangles: B - A; sphere: the D01 patch-centre tangent) projected onto the local tangent plane.
  * Exterior ports use the outward hemisphere, interior ports the inward one (directions always point away from the surface into the
    port's medium). 64 bins = 4 rings uniform in cos(theta) x 16 azimuth sectors (phi = atan2(y, x) + pi; pt86 / D01 convention).
  * Within a (patch, bin) cell the coordinates q = (u_p, v_p, zz, pp) in [0, 1]^4 (zz = 4 cos - ring, pp = 16 phi / 2pi - sector).
    A lattice (n_xy, n_ang) carries multilinear hat functions on q (bin-local; H2 'local441' = (3, 7), ports126.local_stencil).
  * Radiometry: flux atoms -> hat moments m_n = sum flux * hat_n(q); lumped-mass density f(q) = sum (m_n / V_n) hat_n(q)
    (non-negative, flux preserving).
"""
import math
import numpy as np
import torch

import optics128 as O

DT, DEV = O.DT, O.DEV
NZ, NPHI = 4, 16
NB = NZ * NPHI
TWO_PI = 2 * math.pi


class Face:
    def __init__(self, kind, nu, nv, **k):
        self.kind, self.nu, self.nv = kind, nu, nv
        self.k = {a: (O.t3(b) if isinstance(b, (list, tuple, np.ndarray)) else b) for a, b in k.items()}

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
            return O.vdot(q, k['E1']) / float(k['E1'] @ k['E1']), O.vdot(q, k['E2']) / float(k['E2'] @ k['E2'])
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
        return O.normalize(t)


def faces_of(dom):
    """Port partition of each WL128 domain (face order = the domain's constraint order)."""
    if len(dom.cons) == 1 and dom.cons[0][0] == 'ball':
        return [Face('sphere', 8, 4, r=dom.cons[0][2])]
    if dom.name == 'SLAB':
        hx, hy, hz = O.SLAB_HALF
        return [Face('rect', 3, 1, O=[hx, -hy, -hz], E1=[0, 0, 2 * hz], E2=[0, 2 * hy, 0]),       # +x
                Face('rect', 3, 1, O=[-hx, -hy, -hz], E1=[0, 0, 2 * hz], E2=[0, 2 * hy, 0]),      # -x
                Face('rect', 4, 3, O=[-hx, hy, -hz], E1=[2 * hx, 0, 0], E2=[0, 0, 2 * hz]),       # top
                Face('rect', 4, 3, O=[-hx, -hy, -hz], E1=[2 * hx, 0, 0], E2=[0, 0, 2 * hz]),      # bottom
                Face('rect', 4, 1, O=[-hx, -hy, hz], E1=[2 * hx, 0, 0], E2=[0, 2 * hy, 0]),       # +z
                Face('rect', 4, 1, O=[-hx, -hy, -hz], E1=[2 * hx, 0, 0], E2=[0, 2 * hy, 0])]      # -z
    if dom.name == 'PRISM':
        V = O.prism_vertices(); l = O.PRISM_LEN
        A, B, C = V[0], V[1], V[2]                     # right angle, +x leg end, +y leg end
        p3 = lambda v, z: [float(v[0]), float(v[1]), float(z)]
        return [Face('rect', 2, 2, O=p3(A, -l / 2), E1=p3(B - A, 0), E2=[0, 0, l]),                # leg_bottom
                Face('rect', 2, 2, O=p3(A, -l / 2), E1=p3(C - A, 0), E2=[0, 0, l]),                # leg_left
                Face('rect', 2, 2, O=p3(B, -l / 2), E1=p3(C - B, 0), E2=[0, 0, l]),                # hypotenuse
                Face('tri', 1, 1, A=p3(A, l / 2), B=p3(B, l / 2), C=p3(C, l / 2)),                 # +z cap
                Face('tri', 1, 1, A=p3(A, -l / 2), B=p3(B, -l / 2), C=p3(C, -l / 2))]              # -z cap
    raise KeyError(dom.name)


class Ports:
    """Port partition + lattice addressing of one optical domain."""

    def __init__(self, dom):
        self.dom = dom
        self.faces = faces_of(dom)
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
        t = O.normalize(t - n * O.dot(t, n)[:, None])
        b = torch.cross(n, t, dim=-1)
        return t, b, n

    def dir_coords(self, w, t, b, n, side):
        """Direction w (pointing away from the surface into the port's medium) -> (bin, zz, pp, cos). side +1 exterior, -1 interior."""
        z = side * O.dot(w, n)
        x = O.dot(w, t); y = side * O.dot(w, b)        # interior frame (t, -b, -n) keeps right-handedness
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
        return P, fi, O.normalize(w)

    # ---------------------------------------------------------------- boundary sampling
    def sample_boundary(self, n, gen):
        """Area-uniform boundary points: (P, face, pdf_area = 1 / total area)."""
        A = np.asarray(self.face_area); cdf = A / A.sum()
        u = torch.rand((n, 3), generator=gen, dtype=DT, device=DEV)
        fi = torch.as_tensor(np.searchsorted(np.cumsum(cdf), u[:, 0].cpu().numpy(), side='right'), device=DEV).clamp(max=len(A) - 1)
        P = torch.zeros((n, 3), dtype=DT, device=DEV)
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


# ------------------------------------------------------------------------------------------------ lattices
class Lattice:
    """Bin-local multilinear hat lattice (n_xy, n_xy, n_ang, n_ang) on q in [0, 1]^4 (ports126.stencil semantics)."""

    def __init__(self, n_xy, n_ang):
        self.sizes = (n_xy, n_xy, n_ang, n_ang)
        self.per = n_xy * n_xy * n_ang * n_ang
        self.stride = [math.prod(self.sizes[k + 1:]) for k in range(4)]
        # lumped-mass node volumes in q space (boundary nodes carry half a cell per axis)
        vol = np.ones(self.sizes)
        for ax, s in enumerate(self.sizes):
            w = np.full(s, 1.0 / (s - 1)); w[0] = w[-1] = 0.5 / (s - 1)
            shp = [1, 1, 1, 1]; shp[ax] = s
            vol = vol * w.reshape(shp)
        self.vol = torch.as_tensor(vol.reshape(-1), dtype=DT, device=DEV)

    def name(self):
        return f'L{self.sizes[0]}x{self.sizes[2]}'

    def stencil(self, q):
        hi = torch.as_tensor(self.sizes, device=q.device) - 1
        x = q.clamp(0, 1) * hi
        i = torch.minimum(x.floor().long(), hi - 1)
        frac = x - i
        off = (torch.arange(16, device=q.device)[:, None] >> torch.arange(4, device=q.device)[None, :]) & 1
        w = torch.where(off.bool(), frac[:, None, :], 1 - frac[:, None, :]).prod(-1)
        ix = ((i[:, None, :] + off) * torch.as_tensor(self.stride, device=q.device)).sum(-1)
        return ix, w                                         # [n, 16] local node index within the cell, weights

    def node_q(self):
        g = [torch.linspace(0, 1, s, dtype=DT, device=DEV) for s in self.sizes]
        mesh = torch.meshgrid(*g, indexing='ij')
        return torch.stack([m.reshape(-1) for m in mesh], -1)   # [per, 4]

    def splat(self, NP, cell, q, wgt):
        """Hat moments of flux atoms: returns [NP * NB * per, C] (C = wgt channels)."""
        ix, w = self.stencil(q)
        flat = (cell[:, None] * self.per + ix).reshape(-1)
        out = torch.zeros((NP * NB * self.per, wgt.shape[1]), dtype=wgt.dtype, device=wgt.device)
        out.index_add_(0, flat, (w.reshape(-1, 1).to(wgt.dtype) * wgt.repeat_interleave(16, 0)))
        return out

    def density(self, m, cell, q):
        """Lumped-mass reconstructed flux density in q space at (cell, q): sum_n (m_n / V_n) hat_n(q)."""
        ix, w = self.stencil(q)
        # gather only the 16 stencil nodes of each cell ([n, 16, C]); identical to indexing the full [n, per, C] block, without
        # its memory (n = 2^23 samples x per nodes does not fit the card)
        c = m[cell[:, None] * self.per + ix]                     # [n, 16, C]
        return (c / self.vol[ix][:, :, None] * w[:, :, None]).sum(1)


def sample_cells(lat, NP, m, M, gen, max_rays=1 << 23):
    """Stratified q samples in every (patch, bin) cell with non-zero mass; returns (cell, q, flux [n, C])."""
    mass = m.view(NP * NB, lat.per, -1).sum(1)
    act = torch.nonzero(mass.abs().sum(1) > 0)[:, 0]
    s = int(round(M ** 0.25)); M = s ** 4
    g = torch.stack(torch.meshgrid(*[torch.arange(s, device=DEV)] * 4, indexing='ij'), -1).reshape(-1, 4).to(DT)
    cells, qs, fl = [], [], []
    step = max(1, max_rays // M)
    for i in range(0, act.numel(), step):
        a = act[i:i + step]
        cell = a.repeat_interleave(M)
        jit = torch.rand((cell.numel(), 4), generator=gen, dtype=DT, device=DEV)
        q = (g.repeat(a.numel(), 1) + jit) / s
        f = lat.density(m, cell, q) / M
        cells.append(cell); qs.append(q); fl.append(f)
    return torch.cat(cells), torch.cat(qs), torch.cat(fl)
