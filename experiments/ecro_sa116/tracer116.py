"""WL116 tracer: WL115 tracer115 / tracerA2_115 (deep physical suffix estimator to camera event 24, contract v3, C semantics, the
WL115 K x K spatial and Ka x Ka angular sub-bin U constructions) with experiment-local additions only. Nothing in tracer112-115,
tracerA2_115 or a shared file is edited.

  (i)   construct_j: the tracerA2_115.construct_ka joint construction (K x K spatial cells x 64 bins x Ka x Ka sub-bins, the tracer114
        proposal sampling / pinned first vertex / deep probe) run over patch chunks (VRAM), with per-parity counts and sums,
  (ii)  capture_j: the tracer115 camera-conditioned diagnostic deep capture with event-2 cells at (K x K, bin, Ka x Ka sub-bin) on a patch
        subset (diagnostic upper bound only: it depends on the camera),
  (iii) within_bin: continuous within-bin coordinates (fz, fp) in [0, 1] of a direction (the tracerA2_115.sub_bin parameters before
        flooring: fz from the bin's z row, incl. the sphere's extended first ring z in [-1, 0.25), fp from its azimuth sector),
  (iv)  'mod' lookup: the compact representation T(x, w) = M(x, w) * Tb(x, b(w)), with Tb the 'pc' base (CAR blend on the support,
        dense 4 x 4 elsewhere) and M = (1 - w_c) + w_c * sum_j g_j h_j(fz, fp) a geometry-only within-bin modulation on the support
        (tensor-product piecewise-linear hat basis with nz x np nodes; non-negative for g >= 0; linear in the source through Tb).
"""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import tracer115 as T  # noqa: E402
import tracerA2_115 as A2  # noqa: E402

PT, S, mi, dr, F, U = T.PT, T.S, T.mi, T.dr, T.F, T.U
NB = T.NB
LUM = T.LUM

# ------------------------------------------------------------------------------------------------ within-bin bases (Stage B ladder)
# name -> (kind, nz, np): 'hat' = tensor-product piecewise-linear hat basis on nz x np nodes at u = i / (nz - 1) (nz = 1: constant);
# 'pcs' = piecewise-constant Ka x Ka sub-bins (explicit control). Ordered by coefficient count J (ladder order, frozen).
BASES = {'hat2x1': ('hat', 2, 1), 'hat3x1': ('hat', 3, 1), 'hat2x2': ('hat', 2, 2), 'pcs2': ('pcs', 2, 2), 'hat5x1': ('hat', 5, 1),
         'hat3x2': ('hat', 3, 2), 'hat3x3': ('hat', 3, 3), 'hat5x3': ('hat', 5, 3), 'pcs4': ('pcs', 4, 4)}
LADDER = ('hat2x1', 'hat3x1', 'hat2x2', 'pcs2', 'hat5x1', 'hat3x2', 'hat3x3', 'hat5x3', 'pcs4')


def nbasis(name):
    k, a, b = BASES[name]
    return a * b


def hat1(u, n):
    """[..., n] piecewise-linear hat values at u in [0, 1] (n = 1: constant 1)."""
    u = np.asarray(u, np.float64)
    if n == 1:
        return np.ones(u.shape + (1,))
    x = u[..., None] * (n - 1) - np.arange(n)
    return np.maximum(0.0, 1.0 - np.abs(x))


def hat2(fz, fp, nz, np_):
    hz, hp = hat1(fz, nz), hat1(fp, np_)
    return (hz[..., :, None] * hp[..., None, :]).reshape(np.shape(fz) + (nz * np_,))


def subbin_design(name, Ka=8, q=16):
    """A [Ka^2, J]: mean of each basis function over each Ka x Ka sub-bin (index az * Ka + ap) by q x q midpoint quadrature; and the
    uniform-measure Gram G [J, J] and means g [J]."""
    kind, nz, np_ = BASES[name]
    t = (np.arange(Ka * q) + 0.5) / (Ka * q)
    fz, fp = np.meshgrid(t, t, indexing='ij')
    if kind == 'hat':
        H = hat2(fz, fp, nz, np_)                                           # [Ka q, Ka q, J]
    else:
        H = np.zeros(fz.shape + (nz * np_,))
        iz = np.minimum((fz * nz).astype(int), nz - 1); ip = np.minimum((fp * np_).astype(int), np_ - 1)
        H[np.arange(fz.shape[0])[:, None], np.arange(fz.shape[1])[None, :], iz * np_ + ip] = 1.0
    A = H.reshape(Ka, q, Ka, q, -1).mean((1, 3)).reshape(Ka * Ka, -1)
    Hf = H.reshape(-1, H.shape[-1])
    return A, Hf.T @ Hf / Hf.shape[0], Hf.mean(0)


class Ctx116(A2.CtxA2):
    # ------------------------------------------------------------------ continuous within-bin coordinates
    def within_bin(self, pid, w, bn):
        t, bv, nn = self.patch_frame(pid)
        x, y, z = dr.dot(w, t), dr.dot(w, bv), dr.dot(w, nn)
        iz = bn // S.NPHI; ip = bn % S.NPHI
        sph = dr.eq(dr.gather(U, self.PSIDU, pid), S.SID_SPHERE)
        fz = dr.select(sph & dr.eq(iz, 0), (z + 1.0) * (1.0 / 1.25), z * S.NZ - F(iz))
        fp = (dr.atan2(y, x) + math.pi) * (S.NPHI / (2 * math.pi)) - F(ip)
        return dr.clamp(fz, 0., 1.), dr.clamp(fp, 0., 1.)

    # ------------------------------------------------------------------ joint construction over patch chunks
    def construct_j(self, lights, n_sub, seed, Kk, Ka, pids, chunk, b=1, verbose=False):
        """tracerA2_115.construct_ka on chunks of `pids` (chunk c uses seed * 16 + c). Returns (w [P, K2, NB, NA, 2] uint16 per parity,
        S [P, K2, NB, NA, 3, 2] float32 HIGH sums per parity, diag)."""
        pids = np.asarray(pids, np.int64)
        P_ = len(pids); NSK = Kk * Kk; NA = Ka * Ka
        W = np.zeros((P_, NSK, NB, NA, 2), np.uint16); Sm = np.zeros((P_, NSK, NB, NA, 3, 2), np.float32)
        diag = {'mismatch': 0., 'counted': 0., 'launches': 0, 'seconds': 0., 'chunks': []}
        for ci, c0 in enumerate(range(0, P_, chunk)):
            sub = pids[c0:c0 + chunk]
            acc, d = self.construct_ka(lights, n_sub, seed * 16 + ci, 23, Kk, Ka, sub, b=b, verbose=verbose)
            for p in (0, 1):
                if f'w{p}' not in acc:                             # n_sub / b = 1 launch: parity 1 empty
                    continue
                W[c0:c0 + len(sub), ..., p] = acc[f'w{p}'].astype(np.uint16)   # uint16: WL116A budgets up to 1,024 per slot
                for c in range(3):
                    Sm[c0:c0 + len(sub), ..., c, p] = acc[f'HF{p}{c}'].astype(np.float32)
            for k_ in ('mismatch', 'counted', 'launches', 'seconds'):
                diag[k_] += d[k_]
            diag['chunks'].append({'pids': sub.tolist(), 'seed': seed * 16 + ci, 'seconds': d['seconds']})
            del acc
        return W, Sm, diag

    # ------------------------------------------------------------------ camera-conditioned capture at (K x K, bin, Ka x Ka)
    def capture_j(self, lights, cam, res, spp, seed, pids, Kk, Ka, b=16, kmax=24):
        """Diagnostic deep camera pass (tracer115.deep_capture statements) accumulating, for every camera path active at event 2 on
        one of `pids`, n / t{c} (event-2 prefix throughput) / h{c} (camera events 3..kmax) per (local patch, K x K cell, bin, sub-bin).
        Returns (images, {key: [P, K2, NB, NA]})."""
        N = self.N; n = res * res
        loc = -np.ones(N, np.int64); loc[np.asarray(pids)] = np.arange(len(pids))
        LOC = U(np.ascontiguousarray(np.where(loc >= 0, loc, 2 ** 31).astype(np.uint32)))
        P_ = len(pids); NA = Ka * Ka; nc = P_ * Kk * Kk * NB * NA
        meta = (Kk, Ka, LOC, nc)
        cbuf = {k_: dr.zeros(mi.Float64, nc) for k_ in ('n', 't0', 't1', 't2', 'h0', 'h1', 'h2')}
        img = {}
        for launch, done in enumerate(range(0, spp, b)):
            bb = min(b, spp - done); Nl = n * bb
            sd = dr.opaque(mi.UInt64, seed * 1000003 + launch)
            rng = mi.PCG32(size=Nl, initstate=sd, initseq=mi.UInt64(0))
            ray, pix = PT.gen_rays(cam, res, bb, rng)
            o = self._trace_capture_j(ray, Nl, rng, sd, lights, kmax, pix, n, meta, cbuf)
            for k_, v in o.items():
                img[k_] = img.get(k_, 0.) + v
            dr.eval(list(cbuf.values())); dr.sync_thread()
        names = sorted({k_[:-1] for k_ in img})
        res_img = {nm: np.stack([img.get(f'{nm}{c}', np.zeros(n)) for c in range(3)], -1).reshape(res, res, 3) / spp for nm in names}
        out = {k_: np.asarray(v, np.float64).reshape(P_, Kk * Kk, NB, NA) for k_, v in cbuf.items()}
        dr.flush_malloc_cache()
        return res_img, out

    def _trace_capture_j(self, ray, N, rng, sd, lights, kmax, idx, nslots, meta, cb):
        """tracer115._trace_capture (statement-identical transport, no roulette) with one (K, Ka) cell system; per-lane cell index and
        validity carried through compaction."""
        Kk, Ka, LOC, nc = meta
        thr = mi.Color3f(1.)
        active = mi.Bool(True)
        acc = {}; bufs = {}
        cidx = None; cok = None

        def add(name, color):
            for c, ch in enumerate((color.x, color.y, color.z)):
                key = f'{name}{c}'
                acc[key] = acc.get(key, F(0.)) + ch

        def flush(mask):
            keys = sorted(acc)
            vals = [dr.select(mask, acc[k_], 0.) for k_ in keys]
            hq = [dr.select(mask, sum((acc[f'{b_}{c}'] for b_ in T.HIGH_BUCKETS if f'{b_}{c}' in acc), F(0.)), 0.) for c in range(3)]
            dr.eval(vals, hq, idx, cidx, cok); dr.sync_thread()
            for n_, v in zip(keys, vals):
                if n_ not in bufs:
                    bufs[n_] = dr.zeros(mi.Float64, nslots)
                dr.scatter_reduce(dr.ReduceOp.Add, bufs[n_], mi.Float64(v), idx)
            ok = cok & mask
            for c in range(3):
                dr.scatter_reduce(dr.ReduceOp.Add, cb[f'h{c}'], mi.Float64(dr.select(ok, hq[c], 0.)), cidx, ok)
            dr.eval(list(bufs.values()), list(cb.values())); dr.sync_thread()

        for k in range(1, kmax + 1):
            si = self.scene.ray_intersect(ray, active)
            active &= si.is_valid()
            sid = self.shape_id(si); pid, bn = self.patch_bin(si, sid, -ray.d)
            mid = dr.gather(U, self.PMATU, pid, active)
            wi = si.to_local(-ray.d)
            active &= wi.z > 1e-6; wi = dr.select(active, wi, mi.Vector3f(0, 0, 1))
            if k == 2:
                a, b = self.subcoord(si, pid)
                lc = dr.gather(U, LOC, pid)
                ok = active & (lc < 2 ** 31)
                asb = A2.sub_bin(self, pid, -ray.d, bn, Ka)
                cidx = dr.select(ok, ((lc * (Kk * Kk) + self.sub_k(a, b, Kk)) * NB + bn) * (Ka * Ka) + asb, U(0)); cok = ok
                for key, v in (('n', F(1.)), ('t0', thr.x), ('t1', thr.y), ('t2', thr.z)):
                    dr.scatter_reduce(dr.ReduceOp.Add, cb[key], mi.Float64(dr.select(ok, v, 0.)), cidx, ok)
                dr.eval(cidx, cok, list(cb.values()))
            cl = PT.CD.DrClosure83('ER', self.mats.states, mid)
            is_sss = active & dr.eq(mid, 2)
            qs, ep, ew, eb = self.sss_walk(si, ray, rng, lights, is_sss)
            d, ballistic = self.direct(si, wi, cl, lights, active, ~is_sss)
            add(T.T114.bucket_cam(k), thr * (d + qs))
            if k < kmax:
                add(T.T114.bucket_cam(k + 1), thr * ballistic)
            if k == kmax:
                break
            wo, pdf, weight, valid = cl.sample(wi, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active & ~is_sss)
            newray, hs = self.spawn(si, si.to_world(wo))
            eo, es = self.exit_origin(ep, ew)
            newray.o = dr.select(is_sss, eo, newray.o)
            newray.d = dr.select(is_sss, ew, newray.d)
            weight = dr.select(is_sss, eb, weight)
            valid = dr.select(is_sss, dr.max(eb) > 0., valid)
            valid = valid & ~(hs & ~is_sss) & ~(es & is_sss)
            thr *= dr.select(valid, weight, 0.); active &= valid; ray = newray
            dr.eval(thr, active, ray.o, ray.d, rng.state, rng.inc, list(acc.values()))
            if k >= 6 and k % T.T114.COMPACT_EVERY == 0:
                alive = int(dr.count(active)); width = dr.width(active)
                if alive == 0:
                    break
                if alive < 0.5 * width:
                    flush(~active)
                    sel = U(np.flatnonzero(np.asarray(active)).astype(np.uint32))
                    g = lambda x: dr.gather(type(x), x, sel)
                    mt = g(ray.maxt); thr = g(thr); ray = mi.Ray3f(g(ray.o), g(ray.d)); ray.maxt = mt; idx = g(idx)
                    r2 = mi.PCG32(dr.width(sel)); r2.state = g(rng.state); r2.inc = g(rng.inc); rng = r2
                    acc = {k_: g(v) for k_, v in acc.items()}
                    cidx = g(cidx); cok = g(cok)
                    active = dr.full(mi.Bool, True, dr.width(sel))
                    dr.eval(thr, ray.o, ray.d, idx, rng.state, rng.inc, list(acc.values()), cidx, cok, active)
        flush(dr.full(mi.Bool, True, dr.width(thr.x)))
        return {k_: np.asarray(v, np.float64) for k_, v in bufs.items()}

    # ------------------------------------------------------------------ compact-representation lookup
    def lookup(self, rep, cap):
        if rep['kind'] != 'mod':
            return super().lookup(rep, cap)
        base = super().lookup(rep['base'], cap)
        pid, bn, a, b = cap['pid'], cap['bin'], cap['a'], cap['b']
        coff = dr.gather(U, rep['coff'], pid)                      # first child row of the patch (2^31: not on the support)
        on = coff < 2 ** 31
        child = self.sub_k(a, b, 16)
        crow = dr.select(on, coff + child, U(0))
        wc = dr.select(on, dr.gather(F, rep['wch'], crow), F(0.))
        row = crow * NB + bn
        nz, np_ = rep['nz'], rep['np']
        J = nz * np_
        fz, fp = self.within_bin(pid, cap['w'], bn)
        pcs = rep.get('btype', 'hat') == 'pcs'
        def nodes(f, n):
            if n == 1:
                return [(U(0), F(1.))]
            if pcs:                                                    # piecewise-constant sub-bins: one node
                return [(U(dr.clamp(dr.floor(f * n), 0, n - 1)), F(1.))]
            x = f * (n - 1)
            i0 = U(dr.clamp(dr.floor(x), 0, n - 2)); t = x - F(i0)
            return [(i0, 1.0 - t), (i0 + 1, t)]
        mod = [F(0.), F(0.), F(0.)]
        for iz, wz in nodes(fz, nz):
            for ip, wp in nodes(fp, np_):
                j = iz * np_ + ip
                for c in range(3):
                    g = dr.gather(F, rep['G'], (row * 3 + c) * J + j, on)      # G layout [P, 256, NB, 3, J]
                    mod[c] = mod[c] + wz * wp * g
        return [base[c] * ((1.0 - wc) + wc * mod[c]) for c in range(3)]


# ------------------------------------------------------------------------------------------------ host-side tables
def jsums(W, Sm, parity=None):
    """(w [P,K2,NB,NA] float64, L [P,K2,NB,NA,3] float64) from construct_j arrays (both parities or one)."""
    if parity is None:
        return W.sum(-1).astype(np.float64), Sm.sum(-1).astype(np.float64)
    return W[..., parity].astype(np.float64), Sm[..., parity].astype(np.float64)


def pool_sp(x, Kfrom, Kto):
    return T.pool(x, Kfrom, Kto)


def tables_ka(w, L, Kk, Ka_to, Ka_from):
    """U-mean table [P, K2, NB, Ka_to^2, 3] from joint sums (angular pooled Ka_from -> Ka_to); nested fallbacks of tracerA2_115.table_ka."""
    wa = A2.pool_ang(w, Ka_from, Ka_to); La = A2.pool_ang(L, Ka_from, Ka_to)
    return A2.table_ka(wa, La, Kk)


def blend_fine(T4p, Tf, w4, Kf=16):
    """CAR blend with angular sub-bins: (1 - w) up(T4) (broadcast over sub-bins) + w Tf. T4p [P,16,NB,3]; Tf [P,Kf^2,NB,NA,3]; w4 [P,16]."""
    up = T.upsample(T4p, 4, Kf)[:, :, :, None, :]
    w16 = T.upsample(np.asarray(w4, np.float32)[:, :, None, None], 4, Kf)[..., None]   # [P, 256, 1, 1, 1]
    return ((1.0 - w16) * up + w16 * Tf).astype(np.float32)


def child_w(w4, Kf=16):
    """[P, 256] activation of every child (its parent 4 x 4 cell's w)."""
    return T.upsample(np.asarray(w4, np.float32)[:, :, None, None], 4, Kf)[:, :, 0, 0]


def fit_modulation(T8, Tm, name, Ka=8):
    """Least-squares fit of the within-bin modulation coefficients g [P,K2,NB,3,J] to the relative sub-bin profile T8 / Tm
    (T8 [P,K2,NB,Ka^2,3] U means, Tm [P,K2,NB,3] the (child, bin) U mean); projected to g >= 0 (geometry-only, before any source).
    Slots with Tm <= 0 get the identity modulation. (float32 BLAS form of g = pinv(A) . profile.)"""
    A, _, gm = subbin_design(name, Ka)
    pinv = np.linalg.pinv(A).astype(np.float32)                              # [J, Ka^2]
    ok = Tm > 0
    prof = np.where(ok[..., None, :], T8 / np.where(ok, Tm, 1.0)[..., None, :], 1.0).astype(np.float32)   # [P,K2,NB,NA,3]
    sh = prof.shape
    g = np.swapaxes(prof, -1, -2).reshape(-1, sh[3]) @ pinv.T                 # [(P K2 NB 3), J]
    g = np.maximum(g.reshape(sh[0], sh[1], sh[2], 3, -1), 0.0)
    ident = np.linalg.lstsq(A, np.ones(A.shape[0]), rcond=None)[0].astype(np.float32)
    g = np.where(ok[..., None], g, ident)
    return g.astype(np.float32)


def modulated_subbins(g, name, Ka=8):
    """Sub-bin means of the modulation [P,K2,NB,Ka^2,3] (for tensor-level errors)."""
    A, _, _ = subbin_design(name, Ka)
    sh = g.shape
    out = g.reshape(-1, sh[-1]) @ A.T.astype(np.float32)                    # [(P K2 NB 3), Ka^2]
    return np.swapaxes(out.reshape(sh[0], sh[1], sh[2], 3, -1), -1, -2)


def mod_rep(T4, Tb16, w4_sup, pids, g, name, N=1270):
    """'mod' readout representation: base = CAR blend at 16 x 16 (Ka = 1) on pids, dense 4 x 4 elsewhere; modulation g on pids."""
    kind, nz, np_ = BASES[name]
    pids = np.asarray(pids, np.int64)
    fine = blend_fine(T4[pids], Tb16[:, :, :, None, :], w4_sup)[:, :, :, 0, :]
    base = T.pc_hybrid(T4, 4, fine, 16, pids)
    coff = np.full(N, 2 ** 31, np.uint32); coff[np.asarray(pids)] = (np.arange(len(pids)) * 256).astype(np.uint32)
    wch = child_w(w4_sup).reshape(-1).astype(np.float32)
    return {'kind': 'mod', 'btype': kind, 'base': base, 'coff': U(coff), 'wch': F(np.ascontiguousarray(wch)), 'nz': nz, 'np': np_,
            'G': F(np.ascontiguousarray(np.asarray(g, np.float32).reshape(-1)))}


def pca_rep(T4, fine, Kf, Ka, pids):
    """'pca' representation: dense 4 x 4 everywhere, fine [P,Kf^2,NB,Ka^2,3] on pids."""
    return A2.pca_hybrid(T4, 4, fine, Kf, Ka, pids)
