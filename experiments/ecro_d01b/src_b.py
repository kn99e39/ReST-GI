"""WL119B (D01B) Stage C geometry and source encodings in torch (no renderer): object cells at any grid level with the WL119A / lens_b
patch-centre frames, ECRO bins and k x k angular sub-bins, uniform cell sampling, true normals, and the direct irradiance of a spherical
area light per (cell, bin, sub-bin) by solid-angle (cone) sampling of the light. The isolated convex object (sphere or biconvex lens)
cannot occlude itself for a direction on the outer side of its true normal, and the WL119A / WL119B lights lie above the object with no
room surface in between, so the isolated irradiance equals the in-room NEE irradiance of tracer_d01.source (opaque shadow rays)."""
import math
import numpy as np
import torch

import common_d01 as C
import common_b as CB
import lens_b as LB

TWO_PI = 2 * math.pi
IRR_CHUNK = 1 << 22          # irradiance(): elements (light samples x points) per vectorised batch (~100 MB per float64 [n, 3] tensor)
LEVEL_NAMES = {1: 'coarse', 2: 'h2', 4: 'spr', 8: 'f8'}


class ObjGeo:
    def __init__(self, obj_cfg, dev):
        self.cfg = obj_cfg; self.dev = dev
        self.sphere = obj_cfg['shape'] == 'sphere'
        self.c = torch.as_tensor(obj_cfg['c'], dtype=torch.float64, device=dev)
        if not self.sphere:
            ct, cb = LB.cap_centres(np.asarray(obj_cfg['c'], float))
            self.ct = torch.as_tensor(ct, device=dev); self.cb = torch.as_tensor(cb, device=dev)
        self._fr = {}
        self._ar = {}

    # ------------------------------------------------------------------ cells and frames
    def ncell(self, level):
        return C.SPH_NPHI * C.SPH_NZ * level * level if self.sphere else LB.n_patches(level)

    def frames(self, level):
        """[ncell, 3, 3] rows t, b, n (float64) = common_b.Layout / lens_b.patches patch-centre frames."""
        if level not in self._fr:
            if self.sphere:
                cfg = {'object': dict(self.cfg), 'lights': [], 'layout': LEVEL_NAMES[level]}
                L = CB.Layout(cfg); sl = slice(L.NRECT, L.N)
                fr = np.stack([L.PT[sl], L.PB[sl], L.PN[sl]], 1)
            else:
                P = LB.patches(np.asarray(self.cfg['c'], float), level)
                fr = np.array([np.stack([q['t'], q['b'], q['n']]) for q in P])
            self._fr[level] = torch.as_tensor(fr, dtype=torch.float64, device=self.dev)
        return self._fr[level]

    def area(self, level):
        if self.sphere:
            return torch.full((self.ncell(level),), 4 * math.pi * C.R_SPH ** 2 / self.ncell(level), dtype=torch.float64, device=self.dev)
        P = LB.patches(np.asarray(self.cfg['c'], float), level)
        return torch.as_tensor([q['area'] for q in P], dtype=torch.float64, device=self.dev)

    def areas(self, level):
        """[ncell] cell areas at `level` (float64, cached; cell order = cell_of / frames): sphere equal areas 4 pi R^2 / ncell, lens
        from lens_b.patches()['area'] (cap and rim cells differ). Area weights of the cell-level flux ratios (srcan_b)."""
        if level not in self._ar:
            a = self.area(level)
            assert len(a) == self.ncell(level), (len(a), self.ncell(level))
            self._ar[level] = a
        return self._ar[level]

    def surf_of(self, p):
        """Lens face of points on the lens: 2 rim if within the rim band, else 0 top / 1 bottom by the side of the lens mid-plane."""
        q = p - self.c
        r = torch.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
        rim = (q[:, 1].abs() <= LB.EDGE / 2 + 1e-5) & ((r - LB.R_AP).abs() < 2e-3)
        return torch.where(rim, 2, torch.where(q[:, 1] > 0, 0, 1))

    def cell_of(self, p, level):
        """Cell index at `level` of points p [n, 3] on the object surface."""
        if self.sphere:
            snp, snz = C.SPH_NPHI * level, C.SPH_NZ * level
            q = (p - self.c) / C.R_SPH
            iz = torch.clamp(torch.floor((q[:, 1] + 1) * 0.5 * snz), 0, snz - 1).long()
            ip = torch.clamp(torch.floor((torch.atan2(q[:, 2], q[:, 0]) + math.pi) * snp / TWO_PI), 0, snp - 1).long()
            return ip + snp * iz
        nr, ns, nrim, nb = LB.grid(level)
        q = p - self.c
        surf = self.surf_of(p)
        ph = torch.atan2(q[:, 2], q[:, 0])
        top = surf == 0
        cc = torch.where(top[:, None], self.ct[None], self.cb[None])
        sg = torch.where(top, 1.0, -1.0).to(p.dtype)
        cos_t = torch.clamp(sg * (p[:, 1] - cc[:, 1]) / LB.R_CURV, -1, 1)
        ir = torch.clamp(torch.floor((1 - cos_t) / (1 - LB.COS_TMAX) * nr), 0, nr - 1).long()
        js = torch.clamp(torch.floor((ph + math.pi) * ns / TWO_PI), 0, ns - 1).long()
        ib = torch.clamp(torch.floor((q[:, 1] / LB.EDGE + 0.5) * nb), 0, nb - 1).long()
        jr = torch.clamp(torch.floor((ph + math.pi) * nrim / TWO_PI), 0, nrim - 1).long()
        return torch.where(surf == 2, 2 * nr * ns + ib * nrim + jr, surf.long() * nr * ns + ir * ns + js)

    def normal(self, p):
        if self.sphere:
            n = p - self.c
            return n / n.norm(dim=1, keepdim=True)
        surf = self.surf_of(p)
        q = p - self.c
        nrim = torch.stack([q[:, 0], torch.zeros_like(q[:, 0]), q[:, 2]], 1)
        ncap = p - torch.where((surf == 0)[:, None], self.ct[None], self.cb[None])
        n = torch.where((surf == 2)[:, None], nrim, ncap)
        return n / n.norm(dim=1, keepdim=True)

    def sample_cells(self, level, n_per, gen):
        """Uniform points (and true normals, cell ids) n_per per cell at `level` (stratified by cell; uniform in area within a cell)."""
        nc = self.ncell(level)
        cell = torch.arange(nc, device=self.dev).repeat_interleave(n_per)
        a = torch.rand(nc * n_per, generator=gen, device=self.dev, dtype=torch.float64)
        b = torch.rand(nc * n_per, generator=gen, device=self.dev, dtype=torch.float64)
        if self.sphere:
            snp, snz = C.SPH_NPHI * level, C.SPH_NZ * level
            ip = (cell % snp).double(); iz = (cell // snp).double()
            yy = (iz + b) * (2.0 / snz) - 1; ph = (ip + a) * (TWO_PI / snp) - math.pi
            r = torch.sqrt(torch.clamp(1 - yy * yy, min=0))
            n = torch.stack([r * torch.cos(ph), yy, r * torch.sin(ph)], 1)
            return self.c + C.R_SPH * n, n, cell
        nr, ns, nrim, nb = LB.grid(level)
        ncap = nr * ns
        rim = cell >= 2 * ncap
        surf = torch.where(rim, 2, cell // ncap)
        rc = cell % ncap
        ir = (rc // ns).double(); js = (rc % ns).double()
        rr = cell - 2 * ncap
        ib = (rr // nrim).double(); jr = (rr % nrim).double()
        top = surf == 0
        sg = torch.where(top, 1.0, -1.0).double()
        u = (ir + a) / nr; ct = 1 - u * (1 - LB.COS_TMAX); st = torch.sqrt(torch.clamp(1 - ct * ct, min=0)); ph = (js + b) * (TWO_PI / ns) - math.pi
        ncap_v = torch.stack([st * torch.cos(ph), sg * ct, st * torch.sin(ph)], 1)
        cc = torch.where(top[:, None], self.ct[None], self.cb[None])
        pcap = cc + LB.R_CURV * ncap_v
        yr = ((ib + a) / nb - 0.5) * LB.EDGE; phr = (jr + b) * (TWO_PI / nrim) - math.pi
        nrim_v = torch.stack([torch.cos(phr), torch.zeros_like(phr), torch.sin(phr)], 1)
        prim = self.c + torch.stack([LB.R_AP * torch.cos(phr), yr, LB.R_AP * torch.sin(phr)], 1)
        return torch.where(rim[:, None], prim, pcap), torch.where(rim[:, None], nrim_v, ncap_v), cell

    # ------------------------------------------------------------------ bins
    @staticmethod
    def bin_sub(w, fr, k):
        """(ECRO bin, sub-bin in a k x k grid of the bin) of world directions w [n, 3] in frames fr [n, 3, 3] (rows t, b, n);
        directions below the frame horizon fall into ring 0 (tracer_d01.bin_of clamping)."""
        x = (w * fr[:, 0]).sum(1); y = (w * fr[:, 1]).sum(1); z = (w * fr[:, 2]).sum(1)
        zb = torch.clamp(torch.floor(z * C.NZ * k), 0, C.NZ * k - 1).long()
        pb = torch.clamp(torch.floor((torch.atan2(y, x) + math.pi) * (C.NPHI * k / TWO_PI)), 0, C.NPHI * k - 1).long()
        return (zb // k) * C.NPHI + (pb // k), (zb % k) * k + (pb % k)

    @staticmethod
    def om_frame(k, dev):
        """Cos-weighted solid angle (patch frame) of every (bin, sub-bin) [64 * k * k] (= OMEGA_COS for k = 1)."""
        out = torch.zeros(C.NB * k * k, dtype=torch.float64, device=dev)
        for zb in range(C.NZ * k):
            z0, z1 = zb / (C.NZ * k), (zb + 1) / (C.NZ * k)
            om = math.pi * (z1 * z1 - z0 * z0) / (C.NPHI * k)
            for pb in range(C.NPHI * k):
                b = (zb // k) * C.NPHI + (pb // k); s = (zb % k) * k + (pb % k)
                out[b * k * k + s] = om
        return out

    def w_meas(self, level, k, n_pts, n_dir, gen, kind='s'):
        """Exact measure of each input cell (object cell at `level`, ECRO bin x k x k sub-bins of the cell's patch-centre frame) that
        converts a cell-integrated irradiance into the cell-uniform radiance:
          kind 's'  : W_s  = (1/A) int_cell int_{clamped sub-bin} max(w . n_true(x), 0) dw dA, the convention of tracer_d01.source / bin_of
                      (directions below the patch-centre horizon, z_c < 0, are clamped into the lowest sub-ring of ring 0);
          kind 'e1' : W_E1 = (1/A) int_cell int_{sub-bin, z_c >= 0} z_c 1{w . n_true(x) > 1e-3} dw dA, the state-ray convention of E1
                      (patch-centre cosine, rays below the local horizon dropped, z_c < 0 never sampled).
        MC with n_pts uniform points per cell and n_dir directions per point and sub-bin."""
        p, n, cell = self.sample_cells(level, n_pts, gen)
        fr = self.frames(level)[cell]
        nsb = C.NB * k * k
        acc = torch.zeros(self.ncell(level) * nsb, dtype=torch.float64, device=self.dev)
        for sb in range(nsb):
            b = sb // (k * k); s = sb % (k * k)
            zb = (b // C.NPHI) * k + s // k; pb = (b % C.NPHI) * k + s % k
            z0, z1 = zb / (C.NZ * k), (zb + 1) / (C.NZ * k)
            if kind == 's' and zb == 0:
                z0 = -1.0
            dom = (z1 - z0) * TWO_PI / (C.NPHI * k)
            for _ in range(n_dir):
                zz = z0 + (z1 - z0) * torch.rand(len(cell), generator=gen, device=self.dev, dtype=torch.float64)
                ph = (pb + torch.rand(len(cell), generator=gen, device=self.dev, dtype=torch.float64)) * (TWO_PI / (C.NPHI * k)) - math.pi
                r = torch.sqrt(torch.clamp(1 - zz * zz, min=0))
                w = fr[:, 0] * (r * torch.cos(ph))[:, None] + fr[:, 1] * (r * torch.sin(ph))[:, None] + fr[:, 2] * zz[:, None]
                ct = (w * n).sum(1)
                if kind == 's':
                    val = torch.clamp(ct, min=0)
                else:
                    val = torch.where(ct > 1e-3, torch.clamp(zz, min=0), torch.zeros_like(zz))
                acc.index_add_(0, cell * nsb + sb, val * dom)
        return (acc / (n_pts * n_dir)).view(self.ncell(level), nsb)

    def w_true(self, level, k, n_pts, n_dir, gen):
        return self.w_meas(level, k, n_pts, n_dir, gen, 's')

    # ------------------------------------------------------------------ direct irradiance of a spherical light
    def irradiance(self, level, k, lights, n_pts, n_l, gen, pts=None):
        """s[light, cell, bin * k^2 + sub] (RGB-less; lights are white with radiance L) by cone sampling the light sphere from n_pts
        uniform points per cell (or the given (p, n, cell) set), n_l light samples per point."""
        p, n, cell = pts if pts is not None else self.sample_cells(level, n_pts, gen)
        fr = self.frames(level)[cell]
        nsb = C.NB * k * k; nc = self.ncell(level)
        npts_cell = torch.bincount(cell, minlength=nc).double()
        out = torch.zeros(len(lights), nc * nsb, dtype=torch.float64, device=self.dev)
        P = len(p)
        bl = max(1, min(n_l, IRR_CHUNK // max(P, 1)))          # light samples per vectorised batch ([bl, P] directions at once)
        base = cell * nsb
        for li, l in enumerate(lights):
            cl = torch.as_tensor(l['pos'], dtype=torch.float64, device=self.dev); Lr = float(l['L'][0])
            d = cl - p; dist = d.norm(dim=1); ax = d / dist[:, None]
            cmax = torch.sqrt(torch.clamp(1 - (C.R_LIGHT / dist) ** 2, min=0))
            pdf = 1.0 / (TWO_PI * (1 - cmax))
            # orthonormal basis about ax
            hx = torch.where((ax[:, 0].abs() < 0.9)[:, None], torch.tensor([1.0, 0, 0], dtype=torch.float64, device=self.dev),
                             torch.tensor([0.0, 1, 0], dtype=torch.float64, device=self.dev))
            e1 = torch.cross(ax, hx, dim=1); e1 = e1 / e1.norm(dim=1, keepdim=True); e2 = torch.cross(ax, e1, dim=1)
            done = 0
            while done < n_l:
                m = min(bl, n_l - done)
                ct = 1 - torch.rand(m, P, generator=gen, device=self.dev, dtype=torch.float64) * (1 - cmax)[None]
                st = torch.sqrt(torch.clamp(1 - ct * ct, min=0)); ph = TWO_PI * torch.rand(m, P, generator=gen, device=self.dev, dtype=torch.float64)
                w = ax[None] * ct[..., None] + e1[None] * (st * torch.cos(ph))[..., None] + e2[None] * (st * torch.sin(ph))[..., None]
                cs = (w * n[None]).sum(2)
                val = torch.where(cs > 1e-6, Lr * cs / pdf[None], torch.zeros_like(cs))
                b, s = self.bin_sub(w.reshape(-1, 3), fr.unsqueeze(0).expand(m, -1, -1, -1).reshape(-1, 3, 3), k)
                out[li].index_add_(0, (base[None] + (b * (k * k) + s).view(m, P)).reshape(-1), val.reshape(-1))
                done += m
        return (out / (npts_cell.repeat_interleave(nsb)[None] * n_l)).view(len(lights), nc, nsb)

    def chain_inputs(self, xe, we, level, k):
        """Input-cell index (cell * 64 k^2 + bin * k^2 + sub) of chain exits (point xe on the object, outgoing direction we = the
        direction towards the light side = the incident direction reversed, binned as tracer_d01.source bins the direction to the light)."""
        cell = self.cell_of(xe, level)
        b, s = self.bin_sub(we, self.frames(level)[cell], k)
        return cell * (C.NB * k * k) + b * k * k + s


def light_hit(xe, we, lights, dev, chunk=8):
    """[n_lights, n] radiance seen along the rays (xe, we): L if the ray hits the light sphere in front of xe, else 0."""
    out = []
    for i in range(0, len(lights), chunk):
        ls = lights[i:i + chunk]
        cl = torch.as_tensor(np.array([l['pos'] for l in ls]), dtype=xe.dtype, device=dev)
        Lr = torch.as_tensor(np.array([l['L'][0] for l in ls]), dtype=xe.dtype, device=dev)
        oc = xe[None] - cl[:, None]
        b = (oc * we[None]).sum(2); c = (oc * oc).sum(2) - C.R_LIGHT ** 2
        disc = b * b - c
        t = -b - torch.sqrt(torch.clamp(disc, min=0))
        hit = (disc >= 0) & (t > 0)
        out.append(torch.where(hit, Lr[:, None], torch.zeros((), dtype=xe.dtype, device=dev)))
    return torch.cat(out)
