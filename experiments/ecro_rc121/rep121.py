"""WL121: sources, the reference, the grid arm G, the relation arm C, the exact-correspondence arm O and the common evaluation.

Every arm produces a flux histogram on the room faces (geom121 bins); the estimand is its 1 cm disk average (irradiance), read at
continuous query points (bin containing the point) and through the objects' exact correspondence for camera reads.

Source information (all arms consume the SAME source rays of a light):
  practical  ECRO's rule (tracer_d01.Ctx.source): PSRC = 16 fixed uniform points per object patch at layout E, 64 iid NEE samples of
             the area light per point (uniform in the light's cone). Ray flux phi = L * Omega * cos / 64 * A_patch / 16.
  dense      constructible dense NEE set (arm suffix _d): n uniform-area surface points over the whole object, one cone sample each; phi = L * Omega * cos * A / n.
  G bins the rays (flux per input cell); C and O use each ray's surface point and direction.

Arms (all source-independent: nothing is fitted to a light except G_fit, which is fitted on dictionary lights only):
  REF      exact first-object transport of 2 independent dense ray sets (halves A / B); its noise is removed by the debiased metric.
  G        ECRO-compatible linear operator: input cell (patch x bin) -> room cells at a level (25 / 12.5 / 6.25 / 3.125 cm), built by
           cell-uniform exact transport (uniform radiance over the cell: area x bin solid angle, cos-weighted); applied to the binned
           source flux; read piecewise constant (the cell containing the point).
  G*       oracle output grid (diagnostic): the reference's own cell average at a level (information limit of the room cells).
  C        relation cloud: per (input cell, branch group, room face) one parent relation with a shared affine landing map J (weighted
           least squares of the landing on dz) and a distributional response of KMIX Gaussian components (w_k, mu_k, Sigma_k), fitted by
           weighted EM on the affine residuals; applied per source ray as KMIX Gaussian footprints of flux phi * w_k, mean mu_k + J dz,
           covariance Sigma_k + J S J^T + sigma_min^2 I (S: the ray's share of its source stratum). Primary C: KMIX = 4.
  C1       ablation: the same relations with one Gaussian (K = 1: mean, residual covariance).
  C_bin    C fed only the binned source (one pseudo-ray per cell at dz = 0 with the cell-uniform covariance): isolates missing input.
  O        exact correspondence per source ray (no stored relation): exact landing of every branch + finite-difference Jacobian,
           footprint J S J^T + sigma_min^2 I.
"""
import math, time
import numpy as np
import torch
import geom121 as G
import layout121 as LY
from geom121 import DT, DEV, t3, dot, normalize, onb

PSRC, NEM = 16, 64                  # ECRO source points per patch and NEE samples per point
SRC_POINT_SEED = 1211301            # fixed source points (one draw for all lights, as ECRO's fixed rng)
SIGMA_MIN = 1e-3                    # m, footprint floor
R_DISK = 0.01                       # m, estimand disk radius
GROUPS_DIEL = 5                     # branch groups: R, T T, T R T, T R^2 T, rest
N_FIT_MIN = 16                      # samples needed for an affine fit (else mean-only relation)
W_MIN = 1e-6                        # relations below this flux fraction are not stored
KMIX = 4                            # mixture components per (cell, group, face) of the primary candidate C (K = 1: ablation C1)
EM_ITERS = 25
SIG_FLOOR = (5e-4) ** 2             # m^2, covariance floor of a mixture component


def gen(seed):
    g = torch.Generator(device=DEV); g.manual_seed(int(seed) % (2 ** 63)); return g


def light_of(light):
    return t3(light['pos']), float(np.mean(light['L']))


def branch_group(b, kind):
    return 0 if kind != 'diel' else min(b, GROUPS_DIEL - 1)


# ------------------------------------------------------------------------------------------------ sources
def source_practical(lay, light, seed):
    lc, L = light_of(light)
    g0 = gen(SRC_POINT_SEED)
    up = torch.rand((lay.NP, PSRC, 2), generator=g0, dtype=DT, device=DEV)
    pid = torch.arange(lay.NP, device=DEV).repeat_interleave(PSRC * NEM)
    a = up[..., 0].reshape(-1).repeat_interleave(NEM); b = up[..., 1].reshape(-1).repeat_interleave(NEM)
    p, n, face = lay.patch_point(pid, a, b)
    g = gen(seed)
    u = torch.rand((p.shape[0], 2), generator=g, dtype=DT, device=DEV)
    om, Om = G.cone_sample(p, lc, u[:, 0], u[:, 1])
    cs = torch.clamp(dot(om, n), min=0.0)
    area = lay.PA[pid] / PSRC
    phi = L * Om * cs / NEM * area
    S = torch.stack([area / (4 * math.pi), area / (4 * math.pi), Om / NEM / (4 * math.pi), Om / NEM / (4 * math.pi)], -1)
    m = phi > 0
    return dict(p=p[m], n=n[m], face=face[m], om=om[m], phi=phi[m], S=S[m], pid=pid[m], kind='practical', nray=int(p.shape[0]))


def source_dense(lay, light, n, seed):
    lc, L = light_of(light)
    g = gen(seed)
    p, nn, face = lay.surface_uniform(g, n)
    u = torch.rand((n, 2), generator=g, dtype=DT, device=DEV)
    om, Om = G.cone_sample(p, lc, u[:, 0], u[:, 1])
    cs = torch.clamp(dot(om, nn), min=0.0)
    phi = L * Om * cs * lay.area_total / n
    a = lay.area_total / math.sqrt(n); o = Om / math.sqrt(n)
    S = torch.stack([a / (4 * math.pi) * torch.ones_like(o), a / (4 * math.pi) * torch.ones_like(o), o / (4 * math.pi), o / (4 * math.pi)], -1)
    m = phi > 0
    pid = lay.locate(p[m], face[m])
    return dict(p=p[m], n=nn[m], face=face[m], om=om[m], phi=phi[m], S=S[m], pid=pid, kind='dense', nray=n)


def chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


# ------------------------------------------------------------------------------------------------ reference
def ref_hist(body, lay, light, n, seed, chunk=1 << 20):
    h = G.new_hist()
    g = gen(seed + 7)
    for k, s in enumerate(range(0, n, chunk)):
        m = min(chunk, n - s)
        src = source_dense(lay, light, m, seed * 1000 + k)
        G.push_rays(body, src['p'], src['face'], -src['om'], src['phi'] * (m / n), h, None, g)
    return h


# ------------------------------------------------------------------------------------------------ construction (G and C share the trace)
def room_cell(face, u, v, lev):
    """Room cell index at ECRO level lev (1, 2, 4, 8); -1 outside."""
    cs = G.LEVELS[lev]
    out = torch.full_like(face, -1); off = 0
    for f in range(5):
        su, sv = G.FACE_SIZE[f]
        nu, nv = int(round(su / cs)), int(round(sv / cs))
        iu = torch.clamp(torch.floor(u / cs).long(), 0, nu - 1); iv = torch.clamp(torch.floor(v / cs).long(), 0, nv - 1)
        out = torch.where(face == f, off + iv * nu + iu, out)
        off += nu * nv
    return out


def n_room_cells(lev):
    cs = G.LEVELS[lev]
    return sum(int(round(su / cs)) * int(round(sv / cs)) for su, sv in G.FACE_SIZE)


def construct(body, lay, M, seed, levels=(1, 2, 4, 8), cell_chunk=None, want_C=True, want_G=True, Ks=(1, KMIX)):
    """Cell-uniform exact transport of M samples per input cell. Returns G operators {lev: (rows=input cell, cols=room cell, val)}
    (flux fraction per unit input-cell flux) and the C relation tables {K: table} (K = 1: one Gaussian per (cell, group, face);
    K = KMIX: a KMIX-component mixture fitted by weighted EM to the residuals of the same affine fit)."""
    t0 = time.time()
    NG = GROUPS_DIEL if body.kind == 'diel' else 1
    g = gen(seed)
    cell_chunk = cell_chunk or max(1, min((1 << 19) // M, (1 << 24) // n_room_cells(max(levels))))
    Gops = {lev: [] for lev in levels}
    rel = {K: [] for K in Ks}
    nsamp = 0
    for cs in chunks(lay.NCELL, cell_chunk):
        cells = torch.arange(cs.start, cs.stop, device=DEV)
        nc = cells.shape[0]
        cell = cells.repeat_interleave(M)
        p, n, face, om = lay.cell_sample(cell, g)
        w = torch.clamp(dot(om, n), min=0.0)
        Wc = torch.zeros(nc, dtype=DT, device=DEV).index_add_(0, cell - cs.start, w)
        dz = lay.dz(cell, p, om)
        acc = {lev: torch.zeros(nc * n_room_cells(lev), dtype=DT, device=DEV) for lev in levels} if want_G else {}
        mom = torch.zeros(nc * NG * 5, 39, dtype=DT, device=DEV) if want_C else None
        samp = []
        for b, o, wd, tau in G.object_exits(body, p, face, -om, g):
            fc, u, v, _ = G.room_hit(o, wd, None)
            wt = w * tau
            ok = (fc >= 0) & (wt > 0)
            for lev in acc:
                rc = room_cell(fc, u, v, lev)
                acc[lev].index_add_(0, ((cell - cs.start) * n_room_cells(lev) + rc)[ok], wt[ok])
            if want_C:
                gi = branch_group(b, body.kind)
                key = ((cell - cs.start) * NG + gi) * 5 + fc
                Z = torch.cat([torch.ones_like(wt)[:, None], dz], 1)            # [n, 5]
                X = torch.stack([u, v], 1)
                zz = (Z[:, :, None] * Z[:, None, :]).reshape(-1, 25)
                zx = (Z[:, :, None] * X[:, None, :]).reshape(-1, 10)
                xx = torch.stack([u * u, u * v, v * v], 1)
                row = torch.cat([zz, zx, xx, torch.ones_like(wt)[:, None]], 1) * torch.cat([wt[:, None].expand(-1, 38), torch.ones_like(wt)[:, None]], 1)
                mom.index_add_(0, key[ok], row[ok])
                if any(K > 1 for K in Ks):
                    samp.append((key[ok], X[ok], dz[ok], wt[ok]))
        nsamp += cell.shape[0]
        for lev in acc:
            A = acc[lev].reshape(nc, -1) / torch.clamp(Wc[:, None], min=1e-300)
            r, c = torch.nonzero(A, as_tuple=True)
            Gops[lev].append((r + cs.start, c, A[r, c]))
        if want_C:
            r1 = _solve_relations(mom, cs.start, NG, Wc)
            for K in Ks:
                if K == 1:
                    rel[K].append({k: v for k, v in r1.items() if k != 'key'})
                else:
                    rel[K].append(_mixture(r1, *[torch.cat([s[i] for s in samp]) for i in range(4)], K))
            del samp
    out = {'G': {lev: tuple(torch.cat([x[i] for x in Gops[lev]]) for i in range(3)) for lev in levels} if want_G else {},
           'nsamp': nsamp, 'secs': time.time() - t0, 'NG': NG}
    if want_C:
        out['C'] = {K: {k: torch.cat([r[k] for r in rel[K]]) for k in rel[K][0]} for K in Ks}
    return out




def eig2(S):
    """Analytic eigendecomposition of symmetric 2x2 matrices [n, 2, 2] (ascending eigenvalues, eigenvectors as columns, as
    torch.linalg.eigh; cuSOLVER's batched eigh fails beyond a batch size reached here)."""
    a, b, d = S[:, 0, 0], 0.5 * (S[:, 0, 1] + S[:, 1, 0]), S[:, 1, 1]
    m = 0.5 * (a + d); r = torch.sqrt(0.25 * (a - d) ** 2 + b ** 2)
    th = 0.5 * torch.atan2(2 * b, a - d)
    c, s_ = torch.cos(th), torch.sin(th)
    ev = torch.stack([m - r, m + r], 1)
    evec = torch.stack([torch.stack([-s_, c], 1), torch.stack([c, s_], 1)], 2)
    return ev, evec


def _mixture(r1, key, X, dz, w, K):
    """Weighted EM (K components, shared affine mean shift J) on the residuals of the affine fit, per relation. Each component becomes
    one table row (w * pi_k, mu + m_k, J, Sigma_k); 'rid' identifies the parent relation (J is stored once per parent)."""
    nk = int(r1['key'].max()) + 1 if r1['key'].numel() else 1
    lut = torch.full((max(nk, int(key.max()) + 1 if key.numel() else 1),), -1, dtype=torch.long, device=DEV)
    lut[r1['key']] = torch.arange(r1['key'].numel(), device=DEV)
    row = lut[key]
    v = row >= 0
    row, X, dz, w = row[v], X[v], dz[v], w[v]
    R_ = r1['key'].numel()
    res = X - r1['mu'][row] - (r1['J'][row] @ dz[:, :, None])[:, :, 0]
    I2 = torch.eye(2, dtype=DT, device=DEV)
    S0 = r1['Sig'] + SIG_FLOOR * I2
    ev, evec = eig2(S0)
    a = evec * torch.sqrt(ev)[:, None, :]                       # columns: principal axes scaled by their std
    offs = torch.stack([0.8 * a[:, :, 1], -0.8 * a[:, :, 1], 0.8 * a[:, :, 0], -0.8 * a[:, :, 0]], 1)[:, :K]   # [R, K, 2]
    m = offs.clone(); S = (0.5 * S0)[:, None].expand(-1, K, -1, -1).clone() + SIG_FLOOR * I2; pi = torch.full((R_, K), 1.0 / K, dtype=DT, device=DEV)
    for _ in range(EM_ITERS):
        Si = torch.linalg.inv(S); ld = torch.logdet(S)
        d = res[:, None, :] - m[row]                              # [n, K, 2]
        maha = torch.einsum('nki,nkij,nkj->nk', d, Si[row], d)
        lp = torch.log(torch.clamp(pi[row], min=1e-300)) - 0.5 * maha - 0.5 * ld[row]
        resp = torch.softmax(lp, 1) * w[:, None]                  # weighted responsibilities [n, K]
        Nk = torch.zeros((R_, K), dtype=DT, device=DEV).index_add_(0, row, resp)
        mk = torch.zeros((R_, K, 2), dtype=DT, device=DEV).index_add_(0, row, resp[:, :, None] * res[:, None, :])
        m = mk / torch.clamp(Nk[:, :, None], min=1e-300)
        d = res[:, None, :] - m[row]
        Sk = torch.zeros((R_, K, 2, 2), dtype=DT, device=DEV).index_add_(0, row, resp[:, :, None, None] * d[:, :, :, None] * d[:, :, None, :])
        S = Sk / torch.clamp(Nk[:, :, None, None], min=1e-300) + SIG_FLOOR * I2
        pi = Nk / torch.clamp(Nk.sum(1, keepdim=True), min=1e-300)
    small = r1['cnt'] < N_FIT_MIN                                  # too few samples: keep the single Gaussian
    pi = torch.where(small[:, None], torch.cat([torch.ones_like(pi[:, :1]), torch.zeros_like(pi[:, 1:])], 1), pi)
    m = torch.where(small[:, None, None], torch.zeros_like(m), m)
    S = torch.where(small[:, None, None, None], (r1['Sig'] + 0 * I2)[:, None].expand(-1, K, -1, -1), S)
    keep = pi > 1e-6
    rr, kk = torch.nonzero(keep, as_tuple=True)
    return {'cell': r1['cell'][rr], 'face': r1['face'][rr], 'grp': r1['grp'][rr], 'w': r1['w'][rr] * pi[rr, kk],
            'mu': r1['mu'][rr] + m[rr, kk], 'J': r1['J'][rr], 'Sig': S[rr, kk], 'cnt': r1['cnt'][rr], 'rid': rr + 0}


def _solve_relations(mom, base, NG, Wc):
    W = mom[:, 0]
    keep = W > 0
    idx = torch.nonzero(keep, as_tuple=True)[0]
    m = mom[idx]
    A = m[:, :25].reshape(-1, 5, 5); B = m[:, 25:35].reshape(-1, 5, 2); XX = m[:, 35:38]; cnt = m[:, 38]
    Wk = A[:, 0, 0]
    full = cnt >= N_FIT_MIN
    reg = 1e-10 * torch.eye(5, dtype=DT, device=DEV) * Wk[:, None, None]
    beta = torch.zeros_like(B)
    if full.any():
        beta[full] = torch.linalg.solve(A[full] + reg[full], B[full])
    mf = ~full
    beta[mf, 0] = B[mf, 0] / Wk[mf, None]
    mu = beta[:, 0]; J = beta[:, 1:].transpose(1, 2)                          # [n, 2], [n, 2, 4]
    XXm = torch.stack([torch.stack([XX[:, 0], XX[:, 1]], -1), torch.stack([XX[:, 1], XX[:, 2]], -1)], -2)
    BtB = (B.transpose(1, 2) @ beta)
    Sig = (XXm - BtB) / Wk[:, None, None]
    Sig = 0.5 * (Sig + Sig.transpose(1, 2))
    ev, evec = eig2(Sig)
    Sig = evec @ torch.diag_embed(torch.clamp(ev, min=0.0)) @ evec.transpose(1, 2)
    face = idx % 5; grp = (idx // 5) % NG; cl = idx // (5 * NG)
    frac = Wk / Wc[cl]
    keep2 = frac > W_MIN
    return {'cell': (cl + base)[keep2], 'face': face[keep2], 'grp': grp[keep2], 'w': frac[keep2], 'mu': mu[keep2], 'J': J[keep2],
            'Sig': Sig[keep2], 'cnt': cnt[keep2], 'key': idx[keep2]}


def g_bytes(op):
    return int(op[0].numel()) * (4 + 4 + 4)               # COO: row, column, value


# ------------------------------------------------------------------------------------------------ application
def bin_source(lay, src):
    cell = lay.cell_of(lay.locate(src['p'], src['face']), src['om'])
    phi = torch.zeros(lay.NCELL, dtype=DT, device=DEV).index_add_(0, cell, src['phi'])
    return phi


def apply_G(op, phi_in, lev):
    r, c, v = op
    flux = torch.zeros(n_room_cells(lev), dtype=DT, device=DEV).index_add_(0, c, v * phi_in[r])
    return paint_cells(flux, lev)


def paint_cells(flux_cells, lev):
    """Room-cell flux at level lev -> evaluation-bin flux (uniform within the cell)."""
    cs = G.LEVELS[lev]; k = int(round(cs / G.HB))
    h = G.new_hist(); off = 0
    for f in range(5):
        su, sv = G.FACE_SIZE[f]
        nu, nv = int(round(su / cs)), int(round(sv / cs))
        blk = flux_cells[off:off + nu * nv].reshape(nv, nu) / (k * k)
        img = blk.repeat_interleave(k, 0).repeat_interleave(k, 1)
        h[G.FACE_OFF[f]:G.FACE_OFF[f] + img.numel()] = img.reshape(-1)
        off += nu * nv
    return h


def cell_average(h, lev):
    """Oracle output grid: the histogram's own cell averages at a level (flux per bin, uniform within the cell)."""
    cs = G.LEVELS[lev]; k = int(round(cs / G.HB))
    out = G.new_hist()
    for f in range(5):
        nu, nv = G.FACE_NB[f]
        img = h[G.FACE_OFF[f]:G.FACE_OFF[f] + nu * nv].reshape(nv // k, k, nu // k, k).sum((1, 3)) / (k * k)
        out[G.FACE_OFF[f]:G.FACE_OFF[f] + nu * nv] = img.repeat_interleave(k, 0).repeat_interleave(k, 1).reshape(-1)
    return out


class RelTable:
    def __init__(self, Ct, NCELL):
        order = torch.argsort(Ct['cell'], stable=True)
        self.R = {k: v[order] for k, v in Ct.items()}
        cnt = torch.bincount(self.R['cell'], minlength=NCELL)
        self.off = torch.zeros(NCELL + 1, dtype=torch.long, device=DEV); self.off[1:] = torch.cumsum(cnt, 0)
        self.cnt = cnt
        self.n = int(self.R['cell'].numel())

    def nbytes(self):
        """Parent relation (cell id, face, group, J): 4 + 1 + 1 + 32 B; per component (w, mu, Sigma): 4 + 8 + 12 B."""
        par = torch.unique(self.R['cell'].long() * 64 + self.R['grp'].long() * 8 + self.R['face'].long()).numel()
        return int(par) * 38 + self.n * 24


def footprints_C(rt, lay, src, binned=False):
    """(face, mean [n, 2], cov [n, 2, 2], flux [n]) of every (ray, relation) pair."""
    if binned:
        phi = bin_source(lay, src)
        cell = torch.nonzero(phi > 0, as_tuple=True)[0]
        ph = phi[cell]; dz = torch.zeros((cell.shape[0], 4), dtype=DT, device=DEV); S = lay.cell_dz_cov(cell)
    else:
        cell = lay.cell_of(lay.locate(src['p'], src['face']), src['om']); ph = src['phi']
        dz = lay.dz(cell, src['p'], src['om']); S = src['S']
    k = rt.cnt[cell]
    ray = torch.repeat_interleave(torch.arange(cell.shape[0], device=DEV), k)
    start = rt.off[cell]
    pos = torch.arange(ray.shape[0], device=DEV) - torch.repeat_interleave(torch.cumsum(k, 0) - k, k)
    ri = torch.repeat_interleave(start, k) + pos
    J = rt.R['J'][ri]
    mean = rt.R['mu'][ri] + (J @ dz[ray][:, :, None])[:, :, 0]
    cov = rt.R['Sig'][ri] + J @ torch.diag_embed(S[ray]) @ J.transpose(1, 2) + SIGMA_MIN ** 2 * torch.eye(2, dtype=DT, device=DEV)
    return rt.R['face'][ri], mean, cov, ph[ray] * rt.R['w'][ri]


def splat(face, mean, cov, flux, nfp, seed, h=None, chunk=1 << 22):
    """Monte Carlo deposit of Gaussian footprints (nfp samples each) into a flux histogram."""
    h = G.new_hist() if h is None else h
    g = gen(seed)
    a_ = cov[:, 0, 0] + 1e-18; c_ = 0.5 * (cov[:, 0, 1] + cov[:, 1, 0]); d_ = cov[:, 1, 1] + 1e-18   # analytic 2x2 Cholesky
    l11 = torch.sqrt(a_); l21 = c_ / l11; l22 = torch.sqrt(torch.clamp(d_ - l21 * l21, min=0.0))
    L = torch.stack([torch.stack([l11, torch.zeros_like(l11)], 1), torch.stack([l21, l22], 1)], 1)
    n = face.shape[0]
    step = max(1, chunk // nfp)
    for s in chunks(n, step):
        m = s.stop - s.start
        e = torch.randn((m, nfp, 2), generator=g, dtype=DT, device=DEV)
        x = mean[s][:, None, :] + (L[s][:, None] @ e[..., None])[..., 0]
        fc = face[s][:, None].expand(-1, nfp).reshape(-1)
        idx = G.hist_index(fc, x[..., 0].reshape(-1), x[..., 1].reshape(-1)).reshape(m, nfp)
        ok = idx >= 0
        nin = ok.sum(1)
        # a relation's response is supported on its own face: the in-face part of the footprint carries the whole flux
        wfp = torch.where(nin > 0, flux[s] / torch.clamp(nin, min=1), torch.zeros_like(flux[s]))
        wv = wfp[:, None].expand(-1, nfp)
        h.index_add_(0, idx[ok], wv[ok])
    return h


def footprints_O(body, lay, src, hstep=(1e-4, 1e-4)):
    """Exact correspondence per source ray: exact landing of every branch and a central-difference Jacobian with respect to dz
    (surface point moved along (t, b) and re-projected on its face; direction rotated about the ray's ONB)."""
    p, face, om, S = src['p'], src['face'], src['om'], src['S']
    cell = lay.cell_of(lay.locate(p, face), om)
    pid = torch.div(cell, lay.NB, rounding_mode='floor')
    tt, bb = lay.PT[pid], lay.PBv[pid]
    oc = lay.bin_dir(pid, cell % lay.NB); e1, e2 = onb(oc)

    def land(pp, oo):
        out = {}
        for b, o, w, tau in G.object_exits(body, pp, face, -oo, None):
            fc, u, v, _ = G.room_hit(o, w, None)
            out[b] = (fc, torch.stack([u, v], 1), tau)
        return out
    base = land(p, om)
    hu, hw = hstep
    pert = []
    for k in range(4):
        cols = []
        for sgn in (1.0, -1.0):
            if k < 2:
                ax = tt if k == 0 else bb
                pp = body_project(body, p + sgn * hu * ax, face)
                cols.append(land(pp, om))
            else:
                ax = e1 if k == 2 else e2
                cols.append(land(p, normalize(om + sgn * hw * ax)))
        pert.append(cols)
    F, M, CV, PH = [], [], [], []
    for b, (fc, x, tau) in base.items():
        J = torch.zeros((x.shape[0], 2, 4), dtype=DT, device=DEV)
        valid = torch.ones_like(fc, dtype=torch.bool)
        for k in range(4):
            fp, xp, _ = pert[k][0][b]; fm, xm, _ = pert[k][1][b]
            okk = (fp == fc) & (fm == fc)
            # the actual dz step of the perturbation (surface moves are re-projected, so measure them in dz coordinates)
            h = hu if k < 2 else hw
            J[:, :, k] = torch.where(okk[:, None], (xp - xm) / (2 * h), torch.zeros_like(xp))
            valid &= okk
        ok = (fc >= 0) & (tau > 0)
        cov = J @ torch.diag_embed(S) @ J.transpose(1, 2) + SIGMA_MIN ** 2 * torch.eye(2, dtype=DT, device=DEV)
        F.append(fc[ok]); M.append(x[ok]); CV.append(cov[ok]); PH.append((src['phi'] * tau)[ok])
    return torch.cat(F), torch.cat(M), torch.cat(CV), torch.cat(PH)


def body_project(body, p, face):
    out = p.clone()
    for i, (k, c, r) in enumerate(body.cons):
        m = face == i
        if not m.any():
            continue
        q = p[m] - c
        if k == 'ball':
            out[m] = c + r * normalize(q)
        else:
            rr = torch.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2)
            qq = q.clone(); qq[:, 0] = q[:, 0] * r / rr; qq[:, 2] = q[:, 2] * r / rr
            out[m] = c + qq
    return out


# ------------------------------------------------------------------------------------------------ estimand: disk-averaged irradiance
_KER = {}


def disk_kernel():
    if 'k' not in _KER:
        rb = R_DISK / G.HB; n = int(math.ceil(rb))
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        k = ((x * x + y * y) <= rb * rb).astype(np.float64)
        _KER['k'] = torch.as_tensor(k, dtype=DT, device=DEV)[None, None]
    return _KER['k']


def field(h):
    """Flux histogram -> disk-averaged irradiance per evaluation bin (normalised by the in-face disk area)."""
    k = disk_kernel(); pad = k.shape[-1] // 2
    out = torch.empty_like(h)
    for f in range(5):
        nu, nv = G.FACE_NB[f]
        img = h[G.FACE_OFF[f]:G.FACE_OFF[f] + nu * nv].reshape(1, 1, nv, nu)
        s = torch.nn.functional.conv2d(img, k, padding=pad)
        one = torch.nn.functional.conv2d(torch.ones_like(img), k, padding=pad)
        out[G.FACE_OFF[f]:G.FACE_OFF[f] + nu * nv] = (s / one / G.HB ** 2).reshape(-1)
    return out


def lookup(fld, face, u, v):
    idx = G.hist_index(face, u, v)
    return torch.where(idx >= 0, fld[torch.clamp(idx, min=0)], torch.zeros_like(u))


def through_reads(body, cam, res, kind_mask='object'):
    """Camera reads: per pixel the list of (pixel, face, u, v, weight) to combine with a field: object pixels -> every exact branch
    (dielectric: deterministic split; tau * rho / pi); room pixels -> rho / pi at the hit. Pixels that see the light are excluded by the
    caller's mask (the light is not modelled as a camera occluder here: reads use ROI masks away from it)."""
    o, d = G.camera_rays(cam, res)
    hit, t, f = body.enter(o, d)
    pix = torch.arange(o.shape[0], device=DEV)
    P, FC, U, V, W = [], [], [], [], []
    # room pixels
    fc, u, v, tr = G.room_hit(o, d, None)
    room = ~hit & (fc >= 0)
    rho = torch.as_tensor(G.FACE_RHO, dtype=DT, device=DEV)
    P.append(pix[room]); FC.append(fc[room]); U.append(u[room]); V.append(v[room]); W.append(rho[fc[room]] / math.pi)
    if body.kind == 'diel':
        po = o[hit] + t[hit, None] * d[hit]
        for b, oo, w, tau in G.object_exits(body, po, f[hit], d[hit], None):
            fc2, u2, v2, _ = G.room_hit(oo, w, None)
            ok = (fc2 >= 0) & (tau > 0)
            P.append(pix[hit][ok]); FC.append(fc2[ok]); U.append(u2[ok]); V.append(v2[ok]); W.append((tau * rho[torch.clamp(fc2, min=0)] / math.pi)[ok])
    cls = torch.where(hit, 0, torch.where(fc >= 0, 1 + fc, -1))
    return dict(pix=torch.cat(P), face=torch.cat(FC), u=torch.cat(U), v=torch.cat(V), w=torch.cat(W), cls=cls, res=res)


def read_image(fld, R):
    img = torch.zeros(R['res'] * R['res'], dtype=DT, device=DEV)
    img.index_add_(0, R['pix'], R['w'] * lookup(fld, R['face'], R['u'], R['v']))
    return img
