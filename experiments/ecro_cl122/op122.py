"""WL122 (continuous local transport operator, rapid feasibility): local Legendre bases, the oracle-projected coefficient-space
operator, source encoding, application and readout. WL121 geometry / layouts / evaluation are imported unchanged (ecro_rc121).

State semantics (one contract for every cell type; see the worklog):
  input cell i (object patch x incident-direction bin; E1: patch x one window over all directions) with canonical coordinates
  s in [0, 1)^4 (patch parameters a, b of layout121.patch_point and bin parameters of layout121.bin_dir; uniform s = uniform
  area x solid angle). Local basis p_m(s): orthonormal tensor Legendre polynomials on the unit cube, total degree <= d (M = 1 / 5 / 15
  for d = 0 / 1 / 2).
  Incident radiance on the cell L(s) = sum_m alpha_m p_m(s). The STATE is the raw flux-moment vector c_m = int p_m dPhi
  (dPhi = L cos dA domega); from source rays c_m = sum_k phi_k p_m(s_k) (no per-ray information is kept after encoding).
  room cell j (square of side cs on a face) with canonical t in [0, 1)^2, orthonormal basis chi_n(y) = q_n(t) / cs (N = 1 / 3 / 6).
  Output STATE b_n = int E(y) chi_n(y) dA (raw irradiance moments = flux moments); reconstruction E(y) = sum_n b_n chi_n(y).
  Operator block T[j, i] (N x M) = K G^-1 with K[n, m] = int cos p_m tau chi_n(y(s)) ds and Gram G[m, m'] = int cos p_m p_m' ds over
  the cell (both Monte-Carlo with the same cell-uniform samples: a ratio estimator); b = sum_i T[j, i] c_i.
  d = 0 is exactly WL121's cell table G (uniform radiance over the cell; flux-fraction rows; uniform irradiance in the room cell).
"""
import math, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ecro_rc121'))
import geom121 as G  # noqa: E402
import layout121 as LY  # noqa: E402
import rep121 as R  # noqa: E402
from geom121 import DT, DEV, t3, dot, LB, C  # noqa: E402

SQ3, SQ5 = math.sqrt(3.0), math.sqrt(5.0)


# ------------------------------------------------------------------------------------------------ bases
def multi_index(dim, d):
    """Total-degree <= d multi-indices ordered by degree (so the lower-degree basis is a leading sub-block)."""
    out = []
    for deg in range(d + 1):
        def rec(prefix, left, k):
            if k == dim - 1:
                out.append(tuple(prefix + [left])); return
            for e in range(left, -1, -1):
                rec(prefix + [e], left - e, k + 1)
        rec([], deg, 0)
    return out


def leg1(x, k):
    """Orthonormal Legendre on [0, 1]: degree k in {0, 1, 2}."""
    if k == 0:
        return torch.ones_like(x)
    y = 2 * x - 1
    if k == 1:
        return SQ3 * y
    if k == 2:
        return SQ5 * 0.5 * (3 * y * y - 1)
    raise ValueError(k)


def basis(x, d):
    """x [n, dim] in [0, 1)^dim -> [n, M] orthonormal total-degree basis."""
    idx = multi_index(x.shape[1], d)
    P = [[leg1(x[:, a], k) for k in range(d + 1)] for a in range(x.shape[1])]
    cols = []
    for mi in idx:
        v = P[0][mi[0]]
        for a in range(1, x.shape[1]):
            v = v * P[a][mi[a]]
        cols.append(v)
    return torch.stack(cols, 1)


def basis_avg(x, d, h):
    """Exact average of the basis over axis-aligned boxes centred at x with side h (canonical units; separable): the average of
    q_0, q_1 is its centre value and the average of q_2 adds sqrt5 / 2 * h^2."""
    idx = multi_index(x.shape[1], d)
    P = [[leg1(x[:, a], k) + (SQ5 * 0.5 * h * h if k == 2 else 0.0) for k in range(d + 1)] for a in range(x.shape[1])]
    cols = []
    for mi in idx:
        v = P[0][mi[0]]
        for a in range(1, x.shape[1]):
            v = v * P[a][mi[a]]
        cols.append(v)
    return torch.stack(cols, 1)


def nbasis(dim, d):
    return len(multi_index(dim, d))


# ------------------------------------------------------------------------------------------------ canonical coordinates
def canon_in(lay, pid, bn, p, om):
    """Canonical s in [0, 1)^4 of surface points p (patch pid) and incident directions om (bin bn); inverse of patch_point / bin_dir."""
    if lay.shape == 'sphere':
        n = (p - t3(lay.c)) / C.R_SPH
        iz = torch.div(pid, lay.snp, rounding_mode='floor'); ip = pid % lay.snp
        a = (n[:, 1] + 1) * lay.snz / 2 - iz.to(DT)
        ph = torch.atan2(n[:, 2], n[:, 0])
        b = (ph + math.pi) * lay.snp / (2 * math.pi) - ip.to(DT)
    else:
        nr, ns, nrim, nb = lay.lgrid
        ncap = nr * ns
        surf = torch.where(pid < ncap, 0, torch.where(pid < 2 * ncap, 1, 2))
        q = torch.where(surf < 2, pid % ncap, pid - 2 * ncap)
        i1 = torch.where(surf < 2, torch.div(q, ns, rounding_mode='floor'), torch.div(q, nrim, rounding_mode='floor')).to(DT)
        i2 = torch.where(surf < 2, q % ns, q % nrim).to(DT)
        nsec = torch.where(surf < 2, torch.full_like(q, ns), torch.full_like(q, nrim)).to(DT)
        ph = torch.atan2(p[:, 2] - lay.c[2], p[:, 0] - lay.c[0])
        b = (ph + math.pi) * nsec / (2 * math.pi) - i2
        ct, cb = LB.cap_centres(lay.c)
        sg = torch.where(surf == 0, 1.0, -1.0).to(DT)
        ccy = torch.where(surf == 0, torch.full_like(sg, float(ct[1])), torch.full_like(sg, float(cb[1])))
        cos_t = torch.clamp(sg * (p[:, 1] - ccy) / LB.R_CURV, -1, 1)
        a_cap = (1 - cos_t) / (1 - LB.COS_TMAX) * nr - i1
        a_rim = ((p[:, 1] - lay.c[1]) / LB.EDGE + 0.5) * nb - i1
        a = torch.where(surf == 2, a_rim, a_cap)
    t, bv, n = lay.PT[pid], lay.PBv[pid], lay.PN[pid]
    ring = torch.div(bn, lay.NPHI, rounding_mode='floor').to(DT); sec = (bn % lay.NPHI).to(DT)
    z = dot(om, n)
    phd = torch.atan2(dot(om, bv), dot(om, t)) + math.pi
    a3 = z * lay.NZ - ring
    a4 = phd * lay.NPHI / (2 * math.pi) - sec
    s = torch.stack([a, b, a3, a4], 1)
    return torch.clamp(s, 0.0, 1.0 - 1e-12)


def room_local(face, u, v, lev):
    """Room cell index at level lev and canonical t in [0, 1)^2."""
    cs = G.LEVELS[lev]
    rc = R.room_cell(face, u, v, lev)
    tu = u / cs - torch.floor(u / cs); tv = v / cs - torch.floor(v / cs)
    return rc, torch.stack([tu, tv], 1).clamp(0.0, 1.0 - 1e-12)


# ------------------------------------------------------------------------------------------------ operator construction
class PolyOp:
    """Block-sparse coefficient operator: rows (input cell), cols (room cell), blocks [nnz, N, M] (float32)."""

    def __init__(self, rows, cols, blocks, lev, din, dout, ncell):
        self.rows, self.cols, self.blocks = rows.to(torch.int32), cols.to(torch.int32), blocks.to(torch.float32)
        self.lev, self.din, self.dout, self.ncell = lev, din, dout, ncell
        self.M, self.N = blocks.shape[2], blocks.shape[1]

    def nbytes(self):
        return int(self.rows.numel()) * 8 + int(self.blocks.numel()) * 4      # two int32 indices + float32 block per pair

    def nnz(self):
        return int(self.rows.numel())

    def to(self, dev):
        return PolyOp(self.rows.to(dev), self.cols.to(dev), self.blocks.to(dev), self.lev, self.din, self.dout, self.ncell)


def construct(body, lay, Mc, seed, configs, cell_chunk=None, store='cpu'):
    """Oracle projection of the single-event operator for every (din, dout, lev) in configs from ONE set of Mc cell-uniform samples
    per input cell (identical exact first-object transport and random stream as WL121's construct with the same cell_chunk).
    Chunks partition the input cells, so every block is complete within its chunk: T = K G^-1 is formed per chunk and stored in
    float32 (on `store`). Returns ({config: PolyOp}, meta)."""
    t0 = time.time()
    g = R.gen(seed)
    levs = sorted({c[2] for c in configs})
    din_max = {lev: max(c[0] for c in configs if c[2] == lev) for lev in levs}
    dout_max = {lev: max(c[1] for c in configs if c[2] == lev) for lev in levs}
    dmax = max(din_max.values())
    Mm = nbasis(4, dmax)
    cell_chunk = cell_chunk or max(1, (1 << 18) // Mc)
    parts = {c: [] for c in configs}
    nsamp = 0; cond = {}
    for cs in R.chunks(lay.NCELL, cell_chunk):
        cells = torch.arange(cs.start, cs.stop, device=DEV)
        nc = cells.shape[0]
        cell = cells.repeat_interleave(Mc)
        pid = torch.div(cell, lay.NB, rounding_mode='floor'); bn = cell % lay.NB
        u = torch.rand((cell.shape[0], 4), generator=g, dtype=DT, device=DEV)
        p, n, face = lay.patch_point(pid, u[:, 0], u[:, 1])
        om = lay.bin_dir(pid, bn, u[:, 2], u[:, 3])
        w = torch.clamp(dot(om, n), min=0.0)
        Pm = basis(u, dmax)                                                     # s = u exactly (canonical sampling)
        lc = cell - cs.start
        gram = torch.zeros(nc, Mm, Mm, dtype=DT, device=DEV).index_add_(0, lc, w[:, None, None] * Pm[:, :, None] * Pm[:, None, :])
        acc = {lev: [] for lev in levs}
        for b, o, wd, tau in G.object_exits(body, p, face, -om, g):
            fc, uu, vv, _ = G.room_hit(o, wd, None)
            wt = w * tau
            ok = (fc >= 0) & (wt > 0)
            if not bool(ok.any()):
                continue
            for lev in levs:
                M, N = nbasis(4, din_max[lev]), nbasis(2, dout_max[lev])
                rc, tl = room_local(fc[ok], uu[ok], vv[ok], lev)
                Q = basis(tl, dout_max[lev]) / G.LEVELS[lev]
                val = (wt[ok][:, None, None] * Q[:, :, None] * Pm[ok][:, None, :M]).reshape(int(ok.sum()), -1)
                key = lc[ok].long() * R.n_room_cells(lev) + rc.long()
                uk, inv = torch.unique(key, return_inverse=True)
                acc[lev].append((uk, torch.zeros(uk.shape[0], N * M, dtype=DT, device=DEV).index_add_(0, inv, val)))
                del val, Q
        for lev in levs:
            M, N = nbasis(4, din_max[lev]), nbasis(2, dout_max[lev])
            if not acc[lev]:
                continue
            key = torch.cat([a[0] for a in acc[lev]]); val = torch.cat([a[1] for a in acc[lev]])
            uk, inv = torch.unique(key, return_inverse=True)
            K = torch.zeros(uk.shape[0], N * M, dtype=DT, device=DEV).index_add_(0, inv, val).reshape(-1, N, M)
            NR = R.n_room_cells(lev)
            rows = torch.div(uk, NR, rounding_mode='floor'); cols = uk % NR
            for c in configs:
                if c[2] != lev:
                    continue
                Mi, Ni = nbasis(4, c[0]), nbasis(2, c[1])
                Gi = torch.linalg.inv(gram[:, :Mi, :Mi] + 1e-14 * torch.eye(Mi, dtype=DT, device=DEV))
                if c[0] > 0:
                    cond[c[0]] = max(cond.get(c[0], 0.0), float(torch.linalg.cond(gram[:, :Mi, :Mi]).max()))
                blk = torch.einsum('knm,kml->knl', K[:, :Ni, :Mi], Gi[rows]).to(torch.float32)
                parts[c].append(((rows + cs.start).to(torch.int32).to(store), cols.to(torch.int32).to(store), blk.to(store)))
            del K, val
        nsamp += cell.shape[0]
        del acc, Pm, gram
    ops = {}
    for c in configs:
        ops[c] = PolyOp(torch.cat([x[0] for x in parts[c]]), torch.cat([x[1] for x in parts[c]]), torch.cat([x[2] for x in parts[c]]),
                        c[2], c[0], c[1], lay.NCELL)
    meta = {'nsamp': nsamp, 'secs': time.time() - t0, 'gram_cond_max': {str(k): v for k, v in cond.items()}}
    return ops, meta


# ------------------------------------------------------------------------------------------------ source encoding and application
def encode(lay, src, d):
    """Raw flux moments c [NCELL, M] of a source ray set (the rays are discarded afterwards)."""
    pid = lay.locate(src['p'], src['face'])
    bn = lay.bin_of(pid, src['om'])
    s = canon_in(lay, pid, bn, src['p'], src['om'])
    P = basis(s, d)
    c = torch.zeros(lay.NCELL, P.shape[1], dtype=DT, device=DEV)
    c.index_add_(0, pid * lay.NB + bn, src['phi'][:, None] * P)
    return c


def apply(op, c, chunk=None):
    """b [n_room_cells, N] = sum_i T[j, i] c_i (block-sparse, float64 accumulation)."""
    NR = R.n_room_cells(op.lev)
    chunk = chunk or min(1 << 22, (1 << 26) // (op.N * op.M))
    b = torch.zeros(NR, op.N, dtype=DT, device=DEV)
    for s in R.chunks(op.nnz(), chunk):
        r = op.rows[s].to(DEV).long()
        y = torch.einsum('knm,km->kn', op.blocks[s].to(DEV).to(DT), c[r, :op.M])
        b.index_add_(0, op.cols[s].to(DEV).long(), y)
    return b


_BINS = {}


def _bin_geometry(lev):
    """Per evaluation bin: room cell index and canonical t at level lev (bin centres)."""
    if lev not in _BINS:
        F, U, V = [], [], []
        for f in range(5):
            nu, nv = G.FACE_NB[f]
            iv, iu = torch.meshgrid(torch.arange(nv, device=DEV), torch.arange(nu, device=DEV), indexing='ij')
            F.append(torch.full((nu * nv,), f, device=DEV, dtype=torch.long))
            U.append(((iu.reshape(-1).to(DT) + 0.5) * G.HB)); V.append(((iv.reshape(-1).to(DT) + 0.5) * G.HB))
        F, U, V = torch.cat(F), torch.cat(U), torch.cat(V)
        rc, tl = room_local(F, U, V, lev)
        _BINS[lev] = (rc, tl)
    return _BINS[lev]


def paint(b, lev, dout):
    """Reconstructed flux per evaluation bin: exact integral of the reconstructed irradiance over each bin (bins nest in room cells),
    so the painted total equals sum_j b_j0 cs exactly."""
    rc, tl = _bin_geometry(lev)
    N = nbasis(2, dout)
    E_ = (b[rc, :N] * (basis_avg(tl, dout, G.HB / G.LEVELS[lev]) / G.LEVELS[lev])).sum(1)
    return E_ * G.HB ** 2


def neg_stats(h):
    neg = float(torch.clamp(h, max=0.0).sum())
    return {'neg_flux': -neg, 'abs_flux': float(h.abs().sum()), 'sum_flux': float(h.sum()),
            'neg_frac': -neg / max(float(h.abs().sum()), 1e-300)}


def disk_readout(b, lev, dout, face, u, v, nr=6, na=12):
    """Continuous readout: 1 cm disk average of the reconstructed irradiance at query points by a polar quadrature (cost and
    consistency check; the evidence uses the common histogram field of every arm). Points outside the face are dropped."""
    rr = (torch.arange(nr, dtype=DT, device=DEV) + 0.5) / nr
    aa = (torch.arange(na, dtype=DT, device=DEV) + 0.5) / na * 2 * math.pi
    r = (R.R_DISK * torch.sqrt(rr))[:, None] * torch.ones_like(aa)[None]
    du = (r * torch.cos(aa)[None]).reshape(-1); dv = (r * torch.sin(aa)[None]).reshape(-1)
    fu = u[:, None] + du[None]; fv = v[:, None] + dv[None]
    ff = face[:, None].expand_as(fu)
    su = torch.as_tensor([G.FACE_SIZE[k][0] for k in range(5)], dtype=DT, device=DEV)[ff]
    sv = torch.as_tensor([G.FACE_SIZE[k][1] for k in range(5)], dtype=DT, device=DEV)[ff]
    ok = (fu >= 0) & (fu < su) & (fv >= 0) & (fv < sv)
    rc, tl = room_local(ff.reshape(-1), fu.reshape(-1), fv.reshape(-1), lev)
    N = nbasis(2, dout)
    E_ = (b[rc.clamp(min=0), :N] * (basis(tl, dout) / G.LEVELS[lev])).sum(1).reshape(fu.shape)
    return (E_ * ok).sum(1) / ok.sum(1).clamp(min=1)
