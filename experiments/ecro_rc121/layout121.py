"""WL121: object patch layouts, ECRO incident-direction bins, input cells and within-cell coordinates (torch, float64).

Input cell = (object patch, incident-direction bin), as ECRO's source s[N, 64]. Layout levels:
  E   ECRO: sphere 8 x 4 equal-area lat-long patches (D01 Layout), lens L72 (lens_b level 1); 64 bins (4 cos rings x 16 sectors).
  S   SPR: sphere 32 x 16 (D01 SPR_LEV 4), lens lens_b level 4 (1,152 patches); 64 bins.
  F   SPR patches x 256 bins (every ECRO bin split 2 x 2: 8 cos rings x 32 sectors; this batch's sub-bin rule).
  E1, S1  Lambert object (opaque control): E / S patches, one input window over every incident direction (a Lambert response does
      not depend on the incident direction; ECRO's own Lambert HIGH depends only on the binned irradiance sum). Same for G and C.
Patch frames (t, b, n) at the patch centre as D01 (t from the world axis least aligned with n) and lens_b. Bins in the patch frame,
pt86 convention: z = omega . n, phi = atan2(omega . b, omega . t) + pi; bin = ring * nphi + sector; omega points from the surface
towards the source (incident direction reversed). Directions below the patch-frame horizon fall in ring 0 (as ECRO's bin_of clamps).

Within-cell coordinates dz = (du1, du2, dw1, dw2): du = tangent-plane offset of the surface point from the patch centre along (t, b),
in metres; dw = tangent-plane coordinates of omega about the bin-centre direction omega_c (ONB of omega_c), in radians (small angle).
"""
import math
import numpy as np
import torch
import geom121 as G
from geom121 import DT, DEV, t3, dot, normalize, onb, LB, C

LEVELS = {'E': (1, 1), 'S': (4, 1), 'F': (4, 2),           # (patch refinement, bin split per axis)
          'E1': (1, 0), 'S1': (4, 0)}                       # Lambert object: one window over all incident directions (split 0)


def LY_choice(w, n, gen):
    """n iid indices with probability proportional to w (inverse CDF; the CDF is summed on the host in float64 so that the draw is
    bitwise reproducible: CUDA's float cumsum inside torch.multinomial is not deterministic)."""
    cdf = torch.cumsum(w.detach().double().cpu(), 0)
    cdf = (cdf / cdf[-1]).to(w.device)
    u = torch.rand((n,), generator=gen, dtype=DT, device=w.device)
    return torch.clamp(torch.searchsorted(cdf, u, right=True), max=w.shape[0] - 1)


class ObjectLayout:
    def __init__(self, shape, c, level):
        self.shape, self.level = shape, level
        self.c = np.asarray(c, np.float64)
        pr, bs = LEVELS[level]
        self.NZ, self.NPHI = (C.NZ * bs, C.NPHI * bs) if bs > 0 else (1, 1)
        self.NB = self.NZ * self.NPHI
        if shape == 'sphere':
            self.snp, self.snz = C.SPH_NPHI * pr, C.SPH_NZ * pr
            P = []
            for iz in range(self.snz):
                for ip in range(self.snp):
                    zc = -1 + 2 * (iz + .5) / self.snz; ph = -math.pi + 2 * math.pi * (ip + .5) / self.snp; r = math.sqrt(1 - zc * zc)
                    n = np.array([r * math.cos(ph), zc, r * math.sin(ph)])
                    ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
                    P.append(dict(c=self.c + C.R_SPH * n, n=n, t=t, b=np.cross(n, t), area=4 * math.pi * C.R_SPH ** 2 / (self.snz * self.snp)))
            self.area_total = 4 * math.pi * C.R_SPH ** 2
        else:
            P = LB.patches(self.c, pr)
            self.lgrid = LB.grid(pr)
            self.area_total = 2 * LB.CAP_AREA + LB.RIM_AREA
        self.NP = len(P)
        self.PC = t3(np.array([p['c'] for p in P])); self.PN = t3(np.array([p['n'] for p in P]))
        self.PT = t3(np.array([p['t'] for p in P])); self.PBv = t3(np.array([p['b'] for p in P]))
        self.PA = t3(np.array([p['area'] for p in P]))
        self.NCELL = self.NP * self.NB

    # -------------------------------------------------------------------------------------------- surface points
    def patch_point(self, pid, a, b):
        """Uniform-area point in patch pid from (a, b) in [0, 1)^2. Returns (p, n, face)."""
        if self.shape == 'sphere':
            iz = torch.div(pid, self.snp, rounding_mode='floor'); ip = pid % self.snp
            y = -1 + 2 * (iz.to(DT) + a) / self.snz
            ph = -math.pi + 2 * math.pi * (ip.to(DT) + b) / self.snp
            r = torch.sqrt(torch.clamp(1 - y * y, min=0.0))
            n = torch.stack([r * torch.cos(ph), y, r * torch.sin(ph)], -1)
            return t3(self.c) + C.R_SPH * n, n, torch.zeros_like(pid)
        nr, ns, nrim, nb = self.lgrid
        ncap = nr * ns
        surf = torch.where(pid < ncap, 0, torch.where(pid < 2 * ncap, 1, 2))
        q = torch.where(surf < 2, pid % ncap, pid - 2 * ncap)
        i1 = torch.where(surf < 2, torch.div(q, ns, rounding_mode='floor'), torch.div(q, nrim, rounding_mode='floor'))
        i2 = torch.where(surf < 2, q % ns, q % nrim)
        nsec = torch.where(surf < 2, torch.full_like(q, ns), torch.full_like(q, nrim)).to(DT)
        nrad = torch.where(surf < 2, torch.full_like(q, nr), torch.full_like(q, nb)).to(DT)
        ph = -math.pi + 2 * math.pi * (i2.to(DT) + b) / nsec
        uu = (i1.to(DT) + a) / nrad
        ct, cb = LB.cap_centres(self.c)
        cos_t = 1.0 - uu * (1.0 - LB.COS_TMAX); sin_t = torch.sqrt(torch.clamp(1 - cos_t ** 2, min=0.0))
        sg = torch.where(surf == 0, 1.0, -1.0).to(DT)
        ncap_v = torch.stack([sin_t * torch.cos(ph), sg * cos_t, sin_t * torch.sin(ph)], -1)
        pcap = torch.where((surf == 0)[:, None], t3(ct), t3(cb)) + LB.R_CURV * ncap_v
        y = (uu - 0.5) * LB.EDGE
        nrim_v = torch.stack([torch.cos(ph), torch.zeros_like(ph), torch.sin(ph)], -1)
        prim = t3(self.c) + torch.stack([LB.R_AP * torch.cos(ph), y, LB.R_AP * torch.sin(ph)], -1)
        rim = (surf == 2)[:, None]
        return torch.where(rim, prim, pcap), torch.where(rim, nrim_v, ncap_v), surf

    def surface_uniform(self, gen, n):
        """Uniform-area points over the whole object surface. Returns (p, normal, face)."""
        if self.shape == 'sphere':
            u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
            pid = torch.randint(0, self.NP, (n,), generator=gen, device=DEV)
            return self.patch_point(pid, u[:, 0], u[:, 1])
        pid = LY_choice(self.PA, n, gen)
        u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
        return self.patch_point(pid, u[:, 0], u[:, 1])

    def locate(self, p, face):
        """Patch index of surface points p (face = body constraint index; sphere 0; lens 0 top / 1 bottom / 2 rim)."""
        if self.shape == 'sphere':
            n = (p - t3(self.c)) / C.R_SPH
            iz = torch.clamp(torch.floor((n[:, 1] + 1) * self.snz / 2), 0, self.snz - 1).long()
            ph = torch.atan2(n[:, 2], n[:, 0])
            ip = torch.clamp(torch.floor((ph + math.pi) * self.snp / (2 * math.pi)), 0, self.snp - 1).long()
            return ip + self.snp * iz
        nr, ns, nrim, nb = self.lgrid
        ct, cb = LB.cap_centres(self.c)
        ph = torch.atan2(p[:, 2] - self.c[2], p[:, 0] - self.c[0])
        js = torch.clamp(torch.floor((ph + math.pi) * ns / (2 * math.pi)), 0, ns - 1).long()
        jr = torch.clamp(torch.floor((ph + math.pi) * nrim / (2 * math.pi)), 0, nrim - 1).long()
        out = torch.zeros_like(js)
        for s, cc, sg in ((0, ct, 1.0), (1, cb, -1.0)):
            m = face == s
            cos_t = torch.clamp(sg * (p[:, 1] - cc[1]) / LB.R_CURV, -1, 1)
            u = (1 - cos_t) / (1 - LB.COS_TMAX)
            ir = torch.clamp(torch.floor(u * nr), 0, nr - 1).long()
            out = torch.where(m, s * nr * ns + ir * ns + js, out)
        v = (p[:, 1] - self.c[1]) / LB.EDGE + 0.5
        ib = torch.clamp(torch.floor(v * nb), 0, nb - 1).long()
        return torch.where(face == 2, 2 * nr * ns + ib * nrim + jr, out)

    # -------------------------------------------------------------------------------------------- bins
    def bin_of(self, pid, om):
        t, b, n = self.PT[pid], self.PBv[pid], self.PN[pid]
        z = dot(om, n); ph = torch.atan2(dot(om, b), dot(om, t)) + math.pi
        ring = torch.clamp(torch.floor(z * self.NZ), 0, self.NZ - 1).long()
        sec = torch.clamp(torch.floor(ph * self.NPHI / (2 * math.pi)), 0, self.NPHI - 1).long()
        return ring * self.NPHI + sec

    def bin_dir(self, pid, bn, a=None, b=None):
        """Direction in bin bn of patch pid: centre (a = b = None) or uniform in the bin's solid angle from (a, b) in [0, 1)."""
        ring = torch.div(bn, self.NPHI, rounding_mode='floor').to(DT); sec = (bn % self.NPHI).to(DT)
        a = 0.5 if a is None else a; b = 0.5 if b is None else b
        z = (ring + a) / self.NZ
        ph = (sec + b) * 2 * math.pi / self.NPHI - math.pi
        r = torch.sqrt(torch.clamp(1 - z * z, min=0.0))
        return normalize(self.PT[pid] * (r * torch.cos(ph))[:, None] + self.PBv[pid] * (r * torch.sin(ph))[:, None]
                         + self.PN[pid] * z[:, None])

    def cell_of(self, pid, om):
        return pid * self.NB + self.bin_of(pid, om)

    def dz(self, cell, p, om):
        """Within-cell coordinates [n, 4] of surface points p and incident directions om in cell."""
        pid = torch.div(cell, self.NB, rounding_mode='floor'); bn = cell % self.NB
        q = p - self.PC[pid]
        oc = self.bin_dir(pid, bn)
        e1, e2 = onb(oc)
        return torch.stack([dot(q, self.PT[pid]), dot(q, self.PBv[pid]), dot(om, e1), dot(om, e2)], -1)

    def cell_sample(self, cell, gen):
        """Uniform (area x solid angle) sample in each listed cell: returns (p, n_local, face, om)."""
        pid = torch.div(cell, self.NB, rounding_mode='floor'); bn = cell % self.NB
        u = torch.rand((cell.shape[0], 4), generator=gen, dtype=DT, device=DEV)
        p, n, face = self.patch_point(pid, u[:, 0], u[:, 1])
        om = self.bin_dir(pid, bn, u[:, 2], u[:, 3])
        return p, n, face, om

    def cell_dz_cov(self, cell):
        """Covariance diagonal [n, 4] of dz under the cell-uniform distribution (small-angle, flat-patch approximation from the patch
        area and the bin solid angle: per axis area / 12 and Omega_bin / 12 as a square cell)."""
        pid = torch.div(cell, self.NB, rounding_mode='floor')
        a = self.PA[pid]; om = torch.full_like(a, 2 * math.pi / self.NB)
        return torch.stack([a / 12, a / 12, om / 12, om / 12], -1)
