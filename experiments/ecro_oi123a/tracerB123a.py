"""WL123A Stage B tracer: selective (two-tier) refinement of the existing ECRO output tables, realised as oracle probe averages with the
exact source and exact local transport (the Stage A probe machinery, tracer123a, unchanged).

  * object outgoing table (class-2 reads and the class-1 sender re-draw): self.OSEL = {'mask': per level-1 ECRO slot (cell x 64 bins)
    0 / 1, 'coarse': (mode, level, m), 'fine': (mode, level, m)}: a read / entry whose ECRO slot (level 1, m 1: tracer123.Ctx.slot of
    the point and its outgoing direction) is flagged uses the fine spec, every other one the coarse spec (both drawn from the same
    uniforms; the fine table refines the flagged ECRO slot only: the ECRO layout plus one refined block per flagged slot);
  * room readout (class-1 reads): self.RSEL = {'mask': per stationary-rectangle patch (25 cm) 0 / 1, 'coarse': L, 'fine': L}: the read's
    patch selects its sub-cell level;
  * caustic_flux(): the selection input. Light tracing from the workload's spherical area lights (tracer_b.floor_photons sampling:
    uniform points on the light sphere, cosine directions, flux L pi area / n) through delta interactions with the dielectric object
    only (Fresnel-sampled, importance mode); every exit from the object deposits its flux at the exit's ECRO slot (exit point, outgoing
    direction; level 1, m 1); the first non-object hit after an object interaction deposits at its stationary-rectangle patch (25 cm)
    and ends the photon. This is the direct-source part of the object's outgoing table (in ECRO terms EXC x G_S, the part the ECRO source
    recipe acquires) and its first room footprint (ER geometry coupling), evaluated exactly (oracle selection input);
  * masks(): the smallest set of ECRO slots (room patches) holding a fraction q of the deposited flux (ties broken by index).
  * sphere cell frames at levels outside common_b.SPH_LEVELS (e.g. 16) by the common_b.Layout._rebuild_sphere formula;
  * realised_fine(): the fine tier's angular sub-bins are taken in the frame of the fine (level-l) cell, the ECRO bins in the frame of
    the level-1 cell, so a fine entry can straddle ECRO slots (spatial cells nest, angular bins do not). The storable table of the
    selective arm is therefore every fine entry whose domain meets a flagged ECRO slot (a read in a flagged slot always uses such an
    entry); realised_fine() returns that set, evaluated on a deterministic direction grid per fine cell (s x s directions per fine
    sub-bin plus the band down to z = zmin below the fine-frame horizon, which the clamped ring binning maps to ring 0; the level-1 slot
    of a direction depends only on the parent cell and its frame). Used for the state count (code review before the freeze).
With OSEL / RSEL None the tracer is tracer123a (Stage A). Nothing of tracer123a / WL123 is modified."""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import tracer123a as TA  # noqa: E402

TB, C, mi, dr = TA.TB, TA.C, TA.mi, TA.dr
F, U, I32, B_ = TA.F, TA.U, TA.I32, TA.B_
CB = TB.CB
LB = TB.LB
Rng = TB.Rng
MAXD = TB.MAXD
TWO_PI = 2 * math.pi
ZMIN = -0.35                        # lowest fine-frame z of the realised-table direction grid (true-normal tilt within a cell)


def sphere_frames(level):
    """[ncell, 9] (t, b, n) of the sphere grid at `level` by the common_b.Layout._rebuild_sphere formula (cell = iz * snp + ip)."""
    snp, snz = C.SPH_NPHI * level, C.SPH_NZ * level
    out = np.zeros((snz * snp, 9))
    for iz in range(snz):
        for ip in range(snp):
            zc = -1 + 2 * (iz + .5) / snz; ph = -math.pi + 2 * math.pi * (ip + .5) / snp; r = math.sqrt(1 - zc * zc)
            n = np.array([r * math.cos(ph), zc, r * math.sin(ph)])
            ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
            out[iz * snp + ip] = np.concatenate([t, np.cross(n, t), n])
    return out


class Ctx(TA.Ctx):
    OSEL = None
    RSEL = None

    def _frame_table(self, level):
        if self.obj_sphere and level not in CB.SPH_LEVELS.values():
            if not hasattr(self, '_ftab'):
                self._ftab = {}
            if level not in self._ftab:
                self._ftab[level] = F(sphere_frames(level).astype(np.float32).ravel())
            return self._ftab[level]
        return super()._frame_table(level)

    def n_slots1(self):
        return self.n_cells(1) * C.NB

    # ------------------------------------------------------------------------------------------------ selective tables
    def set_osel(self, mask, coarse, fine):
        self.OSEL = None if mask is None else {'mask': U(np.ascontiguousarray(mask, np.uint32)), 'coarse': tuple(coarse), 'fine': tuple(fine)}

    def set_rsel(self, mask, coarse, fine):
        self.RSEL = None if mask is None else {'mask': U(np.ascontiguousarray(mask, np.uint32)), 'coarse': int(coarse), 'fine': int(fine)}

    def _probe_start_obj(self, P, W, S, level, m, mode, u):
        if self.OSEL is None:
            return super()._probe_start_obj(P, W, S, level, m, mode, u)
        o = self.OSEL
        fl = dr.gather(U, o['mask'], self.slot(P, S, W, 1, 1)) > 0
        mc, lc, kc = o['coarse']; mf, lf, kf = o['fine']
        pc, nc, wc = super()._probe_start_obj(P, W, S, lc, kc, mc, u)
        pf, nf, wf = super()._probe_start_obj(P, W, S, lf, kf, mf, u)
        return dr.select(fl, pf, pc), dr.select(fl, nf, nc), dr.select(fl, wf, wc)

    def _probe_start_rect(self, P, PID, level, mode, u):
        if self.RSEL is None or mode == 'pt1':
            return super()._probe_start_rect(P, PID, level, mode, u)
        r = self.RSEL
        fl = dr.gather(U, r['mask'], U(dr.maximum(PID, 0))) > 0
        lev = dr.select(fl, F(float(r['fine'])), F(float(r['coarse'])))
        return super()._probe_start_rect(P, PID, lev, mode, u)

    def probe_reads_sel(self, reads, variants, seed, K=1, chunk_reads=1 << 17):
        """variants: (name, cls, read, snd, osel, rsel) with read / snd as tracer123a.probe_reads_a and osel = (mask, coarse, fine) or
        None, rsel = (mask, coarse, fine) or None (applied for that variant only)."""
        out = {}
        for name, cls, read, snd, osel, rsel in variants:
            self.set_osel(*(osel or (None, None, None))); self.set_rsel(*(rsel or (None, None, None)))
            try:
                out.update(self.probe_reads_a(reads, [(name, cls, read, snd)], seed, K=K, chunk_reads=chunk_reads))
            finally:
                self.OSEL = None; self.RSEL = None
        return out

    # ------------------------------------------------------------------------------------------------ realised fine table
    def parent_cells(self, level):
        """Level-1 cell of every cell of the object grid at `level` (cells nest)."""
        n = self.n_cells(level)
        if self.obj_sphere:
            snp = C.SPH_NPHI * level; i = np.arange(n)
            return (i // snp // level) * C.SPH_NPHI + (i % snp) // level
        P = LB.patches(self.L.LC, level)
        return LB.locate_np(self.L.LC, np.array([q['c'] for q in P]), np.array([q['surf'] for q in P]), 1)

    def cell_areas(self, level):
        """Areas of the object cells at `level` (sphere: equal-area grid)."""
        if self.obj_sphere:
            n = self.n_cells(level); return np.full(n, 4 * math.pi * C.R_SPH ** 2 / n)
        return np.array([q['area'] for q in LB.patches(self.L.LC, level)], np.float64)

    def realised_fine(self, mask_slot, fine, s=None, zmin=None, lanes=1 << 25):
        """Boolean [n_cells(l) * 64 m]: the fine entries (cell at level l, sub-slot of fine_dirs) whose direction grid meets a flagged
        level-1 ECRO slot of mask_slot (see the module docstring). torch on the GPU, float32 (the precision of tracer123.Ctx.slot)."""
        import torch
        _, lf, m = fine
        s = dir_grid_s(m) if s is None else s
        zmin = ZMIN if zmin is None else zmin
        dev = 'cuda'
        Ff = torch.tensor(np.asarray(self._frame_table(lf), np.float32).reshape(-1, 3, 3), device=dev)
        F1 = torch.tensor(np.asarray(self._frame_table(1), np.float32).reshape(-1, 3, 3), device=dev)
        par_np = self.parent_cells(lf)
        msk_np = np.asarray(mask_slot).reshape(-1, C.NB) > 0
        par = torch.tensor(par_np, device=dev); msk = torch.tensor(msk_np.ravel(), device=dev)
        hit = torch.zeros(len(par_np) * C.NB * m, dtype=torch.bool, device=dev)
        cand = torch.tensor(np.nonzero(msk_np[par_np].any(1))[0], device=dev)
        loc_np, e_np = fine_dirs(m, s, zmin)
        loc = torch.tensor(loc_np, dtype=torch.float32, device=dev); e = torch.tensor(e_np, device=dev)
        chunk = max(1, lanes // len(loc_np))
        for c0 in range(0, len(cand), chunk):
            cc = cand[c0:c0 + chunk]
            W = torch.einsum('dj,cji->cdi', loc, Ff[cc])
            q = torch.einsum('cdi,cji->cdj', W, F1[par[cc]])
            zb = torch.clamp(torch.floor(q[..., 2] * C.NZ), 0, C.NZ - 1).long()
            pb = torch.clamp(torch.floor((torch.atan2(q[..., 1], q[..., 0]) + math.pi) * (C.NPHI / TWO_PI)), 0, C.NPHI - 1).long()
            fl = msk[par[cc][:, None] * C.NB + zb * C.NPHI + pb]
            idx = cc[:, None] * (C.NB * m) + e[None, :]
            hit[idx[fl]] = True
            del W, q, zb, pb, fl, idx
        out = hit.cpu().numpy()
        del Ff, F1, par, msk, hit, cand, loc, e
        torch.cuda.empty_cache()
        return out

    # ------------------------------------------------------------------------------------------------ selection input
    def caustic_flux(self, n_photons, seed, chunk=1 << 22):
        """Light-traced direct-source flux at the object's exits (per level-1 ECRO slot) and at the first room patch after the object
        (per stationary-rectangle patch). Returns dict slot [n_slots1], room [NRECT], incident (flux of photons whose first hit is the
        object), exit (total exit flux), truncated (flux of photons still inside after MAXD), n."""
        assert self.obj_sphere or self.obj_lens
        ns = self.n_slots1(); nr = self.L.NRECT
        acc = {'slot': np.zeros(ns), 'room': np.zeros(nr), 'incident': 0.0, 'exit': 0.0, 'truncated': 0.0, 'n': 0}
        ctx = mi.BSDFContext(mi.TransportMode.Importance)
        area = 4 * math.pi * C.R_LIGHT ** 2
        lights = self.cfg['lights']
        per_light = -(-n_photons // len(lights))
        for li, lt in enumerate(lights):
            lc = np.array(lt['pos'], float); w0 = float(np.mean(lt['L'])) * math.pi * area / per_light
            done = 0; k = 0
            while done < per_light:
                n = min(chunk, per_light - done)
                rng = Rng(seed * 7919 + 1000 * li + k, n)
                u = rng.next_2d()
                z = 1 - 2 * u.x; phi = TWO_PI * u.y; r = dr.safe_sqrt(1 - z * z)
                nrm = mi.Vector3f(r * dr.cos(phi), z, r * dr.sin(phi))
                o = mi.Point3f(*[float(v) for v in lc]) + C.R_LIGHT * nrm
                d = mi.Frame3f(nrm).to_world(mi.warp.square_to_cosine_hemisphere(rng.next_2d()))
                ray = mi.Ray3f(o + nrm * 1e-4, d)
                active = dr.full(B_, True, n); thr = dr.full(F, w0, n); touched = dr.full(B_, False, n)
                prev_p = mi.Point3f(0.0); prev_s = U(0)
                for depth in range(MAXD):
                    si = self.scene.ray_intersect(ray, active)
                    on_o = active & si.is_valid() & self.on_object(si)
                    # an object vertex followed by a non-object hit (or a miss): exit at the previous vertex along ray.d
                    ex = active & touched & ~on_o
                    sl = self.slot(prev_p, prev_s, ray.d, 1, 1)
                    pid, _, _ = self.locate(si, -ray.d)
                    hit_r = ex & si.is_valid() & (self.rect_index(si) >= 0) & (pid >= 0) & (pid < nr)
                    dr.eval(on_o, ex, sl, pid, hit_r, thr); dr.sync_thread()
                    # host tallies (Dr.Jit 0.4.6 scatter_reduce inside multi-kernel loops is unreliable: tracer_d01.scatter_add)
                    th = np.asarray(thr, np.float64)
                    if depth == 0:
                        acc['incident'] += float(th[np.asarray(on_o, bool)].sum())
                    e = np.asarray(ex, bool)
                    if e.any():
                        acc['slot'] += np.bincount(np.asarray(sl, np.int64)[e], th[e], minlength=ns)[:ns]
                        acc['exit'] += float(th[e].sum())
                        h = np.asarray(hit_r, bool)
                        acc['room'] += np.bincount(np.asarray(pid, np.int64)[h], th[h], minlength=nr)[:nr]
                    active = B_(on_o)
                    bsdf = si.bsdf(ray)
                    active &= mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
                    bs, bw = bsdf.sample(ctx, si, rng.next_1d(), rng.next_2d(), active)
                    thr = dr.select(active, thr * bw[0], thr)
                    active &= dr.neq(bw[0], 0.0)
                    touched |= active
                    prev_p = dr.select(active, si.p, prev_p)
                    prev_s = dr.select(active, self.lens_face(si) if self.obj_lens else U(0), prev_s)
                    ray = si.spawn_ray(si.to_world(bs.wo))
                    rng.schedule_state(); dr.schedule(ray, thr, active, touched, prev_p, prev_s); dr.eval()
                    if not dr.any(active):
                        break
                if dr.any(active):
                    acc['truncated'] += float(np.asarray(thr, np.float64)[np.asarray(active, bool)].sum())
                del rng
                acc['n'] += n; done += n; k += 1
        return acc


def fine_dirs(m, s, zmin):
    """Deterministic fine-frame direction grid: s x s stratum centres per fine sub-bin (k = sqrt m: NZ k rings uniform in z, NPHI k
    sectors) on the upper hemisphere, 23 rows approaching the pole geometrically (1 - 2^-j / (NZ k s), j = 2..24; development TB7: the
    stratum centres alone missed wedge slivers near the fine-frame pole), plus rows of the same z spacing down to zmin (clamped to ring 0
    by the binning). Returns local
    directions [Nd, 3] and their fine sub-slot index within the cell (bin * m + sub-bin), as tracer123.Ctx.slot computes it."""
    k = int(round(math.sqrt(m))); nz, nphi = C.NZ * k, C.NPHI * k
    zu = (np.arange(nz * s) + .5) / (nz * s)
    zp = 1 - 0.5 ** np.arange(2, 25) / (nz * s)                     # rows towards the pole (the top-ring sub-bins are wedges meeting there)
    nbz = int(math.ceil(-zmin * nz * s)); zl = -(np.arange(nbz) + .5) / (nz * s)
    z = np.concatenate([zu, zp, zl]); ph = (np.arange(nphi * s) + .5) * (TWO_PI / (nphi * s)) - math.pi
    Z, PH = np.meshgrid(z, ph, indexing='ij'); Z = Z.ravel(); PH = PH.ravel()
    r = np.sqrt(np.maximum(1 - Z * Z, 0))
    loc = np.stack([r * np.cos(PH), r * np.sin(PH), Z], 1)
    zb = np.clip(np.floor(Z * nz), 0, nz - 1).astype(np.int64); pb = np.clip(np.floor((PH + math.pi) * (nphi / TWO_PI)), 0, nphi - 1).astype(np.int64)
    e = ((zb // k) * C.NPHI + pb // k) * m + (zb % k) * k + (pb % k)
    return loc, e


def dir_grid_s(m):
    """Strata per fine sub-bin side: about 2^22 upper-hemisphere directions per fine cell (m 16 -> 64, 64 -> 32, 256 -> 16; development:
    with the pole rows, 2^20 left 58 / 359,523 flagged lens surface samples outside the realised set, 2^22 left 13 (sphere 7 -> 2): the
    remaining undercount is sliver-sized, TB7 bounds it at 1e-4 of the flagged samples)."""
    return max(2, int(round(math.sqrt((1 << 22) / (C.NB * m)))))



def coverage_mask(flux, q):
    """Smallest set of entries holding a fraction q of the total flux (descending flux, ties by index); returns uint32 0 / 1."""
    f = np.asarray(flux, np.float64)
    m = np.zeros(len(f), np.uint32)
    tot = f.sum()
    if tot <= 0:
        return m
    order = np.lexsort((np.arange(len(f)), -f))
    cs = np.cumsum(f[order])
    k = int(np.searchsorted(cs, q * tot - 1e-12 * tot) + 1)
    m[order[:min(k, len(f))]] = 1
    return m
