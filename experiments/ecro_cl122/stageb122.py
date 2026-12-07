"""WL122 Stage B (composition), entered through the frozen Stage A gate (rung C11_2). Object: the glass sphere S. Two minimal
multi-event workloads, both outside the Stage A estimand family:

  B1 (concentrated -> distributed): light -> S (exact smooth-dielectric split) -> first room hit y1 -> Lambert reflection at y1
     (face albedo) -> second room hit y2.  Estimand: 1 cm disk-averaged irradiance of the y2 deposits.
  B2 (distributed -> concentrated; the HIGH path family light -> diffuse -> glass -> room): light (sphere emitter) -> first room hit
     y0 (rays that hit S first are excluded) -> Lambert reflection at y0 -> S (exact split) -> room hit y3. Estimand: y3 deposits.
  Lambert rays from the room that hit S are excluded in B1 (another path family); in B2 only Lambert rays that hit S are kept. The
  light sphere is not an occluder (WL121 convention).

Operators (all oracle-projected from cell-uniform exact samples; no training; d = 0 is the cell-grid special case):
  T_S   Stage A object operator (op122.construct; Stage A seeds and budgets): object-cell flux moments -> room irradiance moments.
  T_rr  room -> room Lambert transfer: room irradiance moments b (level l_in, degree din; the room basis is orthonormal so b are the
        expansion coefficients) -> room irradiance moments (level l_out, degree dout). K[n, m] = (A / Ns) sum rho chi_m(y) chi_n(y').
  A_rs  room -> object-cell incident moments: c_m(i) = int_cell L cos p_m dA dw with L = rho E(y(s)) / pi, by cell-uniform samples
        (cell measure = patch area x bin solid angle) traced backwards from the object surface to the room.
  T_D1  directly projected composed B1 operator (object cell moments -> y2 moments; no intermediate projection), Stage A sampling
        followed by one Lambert sample per exit branch.
  T_D2  directly projected composed B2 operator (room moments of the direct light -> y3 moments; no projection on object cells).
Chains: B1  SEQ = T_rr . T_S (intermediate state: room moments at the rung's level);  DIR = T_D1.
        B2  SEQ = T_S . A_rs (intermediate state: object-cell moments);  DIR = T_D2.
Grid compositions: the same chains with d = 0 at input level lv in {E, S, F} and room level l (Stage A grid family).
Sources: B1 the practical object source of Stage A (encoded once; rays discarded); B2 the light's direct irradiance on the room, encoded
from NSRC_B2 emitter rays into room moments (rays discarded). Every arm of a light consumes the same encoded source.
"""
import json, math, os, sys, time, zlib
from pathlib import Path
import numpy as np
import torch

import op122 as P
import jobs122 as J
import eval121 as E, layout121 as LY, rep121 as R, geom121 as G
from geom121 import DEV, DT, t3, dot

HERE = Path(__file__).resolve().parent
OBJ = 'S'
RUNG = (1, 1, 2)                     # Stage B rung (frozen Stage A gate: the qualifying rung with the fewest bytes)
DESC_RUNG = (2, 2, 2)                # descriptive second rung
GRID = {'E': (1, 2, 4, 8), 'S': (1, 4, 8), 'F': (1, 4, 8)}
BUDB = {'NS_ROOM': 1 << 25,          # samples per room-side operator (T_rr, T_D2), spread uniformly over the input room cells
        'NS_ARS': 1 << 25,           # object-cell samples of A_rs per input level (spread over the cells)
        'M_D1': 8192,                # samples per object cell for T_D1 (Stage A E budget)
        'NSRC_B2': 1 << 22,          # emitter rays encoding the B2 source
        'NREF_B1': 1 << 24, 'NREF_B2': 1 << 26}     # reference rays per half (dense object source / emitter rays)
FACE_N = None


def seedB(kind, key, idx):
    base = {'ref': 21, 'src': 22, 'cons': 23, 'test': 24}[kind]
    return 1222000000 + base * 10 ** 6 + (zlib.crc32(str(key).encode()) % 997) * 1000 + int(idx)


def face_n():
    global FACE_N
    if FACE_N is None:
        FACE_N = t3(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, -1, 0]], np.float64))
    return FACE_N


RHO = None


def rho(face):
    global RHO
    if RHO is None:
        RHO = torch.as_tensor(G.FACE_RHO, dtype=DT, device=DEV)
    return RHO[face]


def world(face, u, v):
    p = torch.zeros(face.shape[0], 3, dtype=DT, device=DEV)
    for f in range(5):
        m = face == f
        if m.any():
            p[m] = G.uv_to_world(f, u[m], v[m])
    return p


_RC = {}


def room_cells(lev):
    if lev not in _RC:
        cs = G.LEVELS[lev]; F, IU, IV = [], [], []
        for f in range(5):
            su, sv = G.FACE_SIZE[f]; nu, nv = int(round(su / cs)), int(round(sv / cs))
            iv, iu = torch.meshgrid(torch.arange(nv, device=DEV), torch.arange(nu, device=DEV), indexing='ij')
            F.append(torch.full((nu * nv,), f, device=DEV, dtype=torch.long)); IU.append(iu.reshape(-1)); IV.append(iv.reshape(-1))
        _RC[lev] = (torch.cat(F), torch.cat(IU), torch.cat(IV))
    return _RC[lev]


def lambert(body, face, u, v, g, keep):
    """One cosine-sampled Lambert ray from room points. keep = 'miss_S' (B1: rays that hit S are dropped) or 'hit_S' (B2: only rays
    that hit S are kept). Returns (o, d, weight rho, S-entry (hit, t, f))."""
    n = face_n()[face]
    o = world(face, u, v) + 1e-7 * n
    w = torch.rand((face.shape[0], 2), generator=g, dtype=DT, device=DEV)
    d = G.cosine_dir(n, w[:, 0], w[:, 1])
    hit, tS, fS = body.enter(o, d)
    fr, _, _, tr = G.room_hit(o, d, None)
    sfirst = hit & (tS < tr)
    ok = ~sfirst & (fr >= 0) if keep == 'miss_S' else sfirst
    return o, d, rho(face) * ok.to(DT), (hit, tS, fS)


def gapply(op, c, nout, chunk=None):
    """Generic block-sparse application b [nout, N] = sum T[j, i] c_i (float64 accumulation, blocks moved per chunk)."""
    chunk = chunk or min(1 << 22, (1 << 26) // (op.N * op.M))
    b = torch.zeros(nout, op.N, dtype=DT, device=DEV)
    for s in R.chunks(op.nnz(), chunk):
        r = op.rows[s].to(DEV).long()
        b.index_add_(0, op.cols[s].to(DEV).long(), torch.einsum('knm,km->kn', op.blocks[s].to(DEV).to(DT), c[r, :op.M]))
    return b


def _reduce(keys, vals, N, M):
    uk, inv = torch.unique(keys, return_inverse=True)
    return uk, torch.zeros(uk.shape[0], N * M, dtype=DT, device=DEV).index_add_(0, inv, vals).reshape(-1, N, M)


# ------------------------------------------------------------------------------------------------ room-input operators
def construct_room(body, kind, lev_in, configs, ns_total, seed, lay=None, chunk_cells=None):
    """Room-input operators from ns_total cell-uniform samples over the room cells of lev_in.
    kind 'rr': T_rr (configs (din, dout, lev_out)); kind 'd2': T_D2 (Lambert -> S exact split -> room; configs (din, dout, lev_out)).
    Input basis: orthonormal chi_m (exact Gram = identity: b are the expansion coefficients). Returns {config: PolyOp}."""
    g = R.gen(seed)
    F, IU, IV = room_cells(lev_in)
    NRi = F.shape[0]; cs = G.LEVELS[lev_in]
    ms = max(1, ns_total // NRi)
    dmax_in = max(c[0] for c in configs); levs = sorted({c[2] for c in configs})
    dmax_out = {l: max(c[1] for c in configs if c[2] == l) for l in levs}
    chunk_cells = chunk_cells or max(1, (1 << 19) // ms)
    parts = {c: [] for c in configs}
    for ch in R.chunks(NRi, chunk_cells):
        cell = torch.arange(ch.start, ch.stop, device=DEV).repeat_interleave(ms)
        t = torch.rand((cell.shape[0], 2), generator=g, dtype=DT, device=DEV)
        face = F[cell]; u = (IU[cell].to(DT) + t[:, 0]) * cs; v = (IV[cell].to(DT) + t[:, 1]) * cs
        o, d, wr, (hit, tS, fS) = lambert(body, face, u, v, g, 'miss_S' if kind == 'rr' else 'hit_S')
        Pin = P.basis(t, dmax_in) * (cs / ms)                                   # chi_m(y) * A / ms  (chi = q / cs, A = cs^2)
        outs = []
        if kind == 'rr':
            fr, ur, vr, _ = G.room_hit(o, d, None)
            outs.append((fr, ur, vr, wr))
        else:
            m = wr > 0
            Pe = o[m] + tS[m][:, None] * d[m]
            for b_, oo, ww, tau in G.object_exits(body, Pe, fS[m], d[m], g):
                fr, ur, vr, _ = G.room_hit(oo, ww, None)
                full = torch.zeros_like(wr); full[m] = tau
                ff = torch.full_like(face, -1); ff[m] = fr
                uu = torch.zeros_like(u); uu[m] = ur; vv = torch.zeros_like(v); vv[m] = vr
                outs.append((ff, uu, vv, wr * full))
        lc = cell - ch.start
        for lev in levs:
            N, Mm = P.nbasis(2, dmax_out[lev]), P.nbasis(2, dmax_in)
            keys, vals = [], []
            for fr, ur, vr, wt in outs:
                ok = (fr >= 0) & (wt > 0)
                if not bool(ok.any()):
                    continue
                rc, tl = P.room_local(fr[ok], ur[ok], vr[ok], lev)
                Q = P.basis(tl, dmax_out[lev]) / G.LEVELS[lev]
                vals.append((wt[ok][:, None, None] * Q[:, :, None] * Pin[ok][:, None, :]).reshape(int(ok.sum()), -1))
                keys.append(lc[ok].long() * R.n_room_cells(lev) + rc.long())
            if not keys:
                continue
            uk, K = _reduce(torch.cat(keys), torch.cat(vals), N, Mm)
            NR = R.n_room_cells(lev)
            rows = torch.div(uk, NR, rounding_mode='floor') + ch.start; cols = uk % NR
            for c in configs:
                if c[2] == lev:
                    Mi, Ni = P.nbasis(2, c[0]), P.nbasis(2, c[1])
                    parts[c].append((rows.to(torch.int32).cpu(), cols.to(torch.int32).cpu(), K[:, :Ni, :Mi].to(torch.float32).cpu()))
    return {c: P.PolyOp(*[torch.cat([x[i] for x in parts[c]]) for i in range(3)], c[2], c[0], c[1], NRi) for c in configs}


def construct_ars(body, lay, lev_room, din_room, dobj, ns_total, seed, chunk_cells=None):
    """A_rs: room irradiance moments (lev_room, degree din_room) -> object-cell incident flux moments (layout lay, degree dobj).
    c_m(i) = V_i E_s[cos p_m(s) rho E(y(s)) / pi] with s cell-uniform; V_i = patch area x bin solid angle (bins are uniform in
    (cos theta, phi) over the outward hemisphere: solid angle 2 pi / NB). Rows = room cell, cols = object cell (gapply nout = NCELL)."""
    g = R.gen(seed)
    mc = max(1, ns_total // lay.NCELL)
    chunk_cells = chunk_cells or max(1, (1 << 19) // mc)
    Min, Nout = P.nbasis(2, din_room), P.nbasis(4, dobj)
    NR = R.n_room_cells(lev_room); csr = G.LEVELS[lev_room]
    parts = []
    for ch in R.chunks(lay.NCELL, chunk_cells):
        cell = torch.arange(ch.start, ch.stop, device=DEV).repeat_interleave(mc)
        pid = torch.div(cell, lay.NB, rounding_mode='floor'); bn = cell % lay.NB
        s = torch.rand((cell.shape[0], 4), generator=g, dtype=DT, device=DEV)
        p, n, face = lay.patch_point(pid, s[:, 0], s[:, 1])
        om = lay.bin_dir(pid, bn, s[:, 2], s[:, 3])
        w = torch.clamp(dot(om, n), min=0.0)
        fr, ur, vr, _ = G.room_hit(p + 1e-7 * n, om, None)
        ok = (fr >= 0) & (w > 0)
        if not bool(ok.any()):
            continue
        V = lay.PA[pid[ok]] * (2 * math.pi / lay.NB) / mc
        rc, tl = P.room_local(fr[ok], ur[ok], vr[ok], lev_room)
        chi = P.basis(tl, din_room) / csr
        Pm = P.basis(s[ok], dobj)
        val = ((V * w[ok] * rho(fr[ok]) / math.pi)[:, None, None] * Pm[:, :, None] * chi[:, None, :]).reshape(int(ok.sum()), -1)
        key = rc.long() * lay.NCELL + cell[ok].long()
        uk, K = _reduce(key, val, Nout, Min)
        parts.append((torch.div(uk, lay.NCELL, rounding_mode='floor').to(torch.int32).cpu(), (uk % lay.NCELL).to(torch.int32).cpu(),
                      K.to(torch.float32).cpu()))
    # chunks partition object cells but rows are room cells: merge duplicates (room cell, object cell) cannot repeat across chunks
    return P.PolyOp(*[torch.cat([x[i] for x in parts]) for i in range(3)], lev_room, din_room, dobj, NR)


def construct_d1(body, lay, Mc, seed, configs, cell_chunk=None):
    """T_D1: Stage A cell-uniform object samples, exact split, then one Lambert sample per exit branch (rays hitting S dropped);
    T = K G^-1 per chunk with the Stage A Gram. configs (din, dout, lev)."""
    g = R.gen(seed)
    levs = sorted({c[2] for c in configs})
    dmax = max(c[0] for c in configs); Mm = P.nbasis(4, dmax)
    dout_max = {l: max(c[1] for c in configs if c[2] == l) for l in levs}
    cell_chunk = cell_chunk or max(1, (1 << 18) // Mc)
    parts = {c: [] for c in configs}
    for ch in R.chunks(lay.NCELL, cell_chunk):
        cells = torch.arange(ch.start, ch.stop, device=DEV); nc = cells.shape[0]
        cell = cells.repeat_interleave(Mc)
        pid = torch.div(cell, lay.NB, rounding_mode='floor'); bn = cell % lay.NB
        u = torch.rand((cell.shape[0], 4), generator=g, dtype=DT, device=DEV)
        p, n, face = lay.patch_point(pid, u[:, 0], u[:, 1])
        om = lay.bin_dir(pid, bn, u[:, 2], u[:, 3])
        w = torch.clamp(dot(om, n), min=0.0)
        Pm = P.basis(u, dmax); lc = cell - ch.start
        gram = torch.zeros(nc, Mm, Mm, dtype=DT, device=DEV).index_add_(0, lc, w[:, None, None] * Pm[:, :, None] * Pm[:, None, :])
        acc = {l: [] for l in levs}
        for b_, o, wd, tau in G.object_exits(body, p, face, -om, g):
            f1, u1, v1, _ = G.room_hit(o, wd, None)
            ok1 = f1 >= 0
            f1c = torch.where(ok1, f1, torch.zeros_like(f1))
            o2, d2, wr, _ = lambert(body, f1c, u1, v1, g, 'miss_S')
            f2, u2, v2, _ = G.room_hit(o2, d2, None)
            wt = w * tau * wr * ok1.to(DT)
            ok = (f2 >= 0) & (wt > 0)
            if not bool(ok.any()):
                continue
            for l in levs:
                N = P.nbasis(2, dout_max[l])
                rc, tl = P.room_local(f2[ok], u2[ok], v2[ok], l)
                Q = P.basis(tl, dout_max[l]) / G.LEVELS[l]
                acc[l].append((lc[ok].long() * R.n_room_cells(l) + rc.long(),
                               (wt[ok][:, None, None] * Q[:, :, None] * Pm[ok][:, None, :]).reshape(int(ok.sum()), -1)))
        for l in levs:
            if not acc[l]:
                continue
            N = P.nbasis(2, dout_max[l])
            uk, K = _reduce(torch.cat([a[0] for a in acc[l]]), torch.cat([a[1] for a in acc[l]]), N, Mm)
            NR = R.n_room_cells(l)
            rows = torch.div(uk, NR, rounding_mode='floor'); cols = uk % NR
            for c in configs:
                if c[2] != l:
                    continue
                Mi, Ni = P.nbasis(4, c[0]), P.nbasis(2, c[1])
                Gi = torch.linalg.inv(gram[:, :Mi, :Mi] + 1e-14 * torch.eye(Mi, dtype=DT, device=DEV))
                blk = torch.einsum('knm,kml->knl', K[:, :Ni, :Mi], Gi[rows]).to(torch.float32)
                parts[c].append(((rows + ch.start).to(torch.int32).cpu(), cols.to(torch.int32).cpu(), blk.cpu()))
    return {c: P.PolyOp(*[torch.cat([x[i] for x in parts[c]]) for i in range(3)], c[2], c[0], c[1], lay.NCELL) for c in configs}


# ------------------------------------------------------------------------------------------------ sources and references
def emitter_rays(light, n, g):
    """Uniform-area points on the light sphere, cosine directions about the outward normal; flux per ray L pi A / n."""
    lc, L = R.light_of(light)
    z = torch.rand((n, 4), generator=g, dtype=DT, device=DEV)
    ct = 1 - 2 * z[:, 0]; st = torch.sqrt(torch.clamp(1 - ct * ct, min=0.0)); ph = 2 * math.pi * z[:, 1]
    nn = torch.stack([st * torch.cos(ph), ct, st * torch.sin(ph)], 1)
    o = lc + (G.R_LIGHT + 1e-7) * nn
    d = G.cosine_dir(nn, z[:, 2], z[:, 3])
    return o, d, torch.full((n,), L * math.pi * 4 * math.pi * G.R_LIGHT ** 2 / n, dtype=DT, device=DEV)


def direct_room(body, o, d):
    """First room hit of emitter rays; rays that hit S first are dropped (face -1)."""
    hit, tS, _ = body.enter(o, d)
    fr, ur, vr, tr = G.room_hit(o, d, None)
    fr = torch.where(hit & (tS < tr), torch.full_like(fr, -1), fr)
    return fr, ur, vr


def floor_img(fld, k=4):
    """Floor irradiance field (disk-averaged evaluation bins), k x k mean-pooled, float32 (presentation)."""
    nu, nv = G.FACE_NB[0]
    im = fld[G.FACE_OFF[0]:G.FACE_OFF[0] + nu * nv].reshape(1, 1, nv, nu)
    return torch.nn.functional.avg_pool2d(im, k).reshape(nv // k, nu // k).cpu().numpy().astype(np.float32)


def encode_room(fr, ur, vr, phi, lev, d):
    ok = fr >= 0
    rc, tl = P.room_local(fr[ok], ur[ok], vr[ok], lev)
    b = torch.zeros(R.n_room_cells(lev), P.nbasis(2, d), dtype=DT, device=DEV)
    b.index_add_(0, rc, phi[ok][:, None] * P.basis(tl, d) / G.LEVELS[lev])
    return b


def ref_b1(body, lay, light, n, seed, chunk=1 << 20):
    h = G.new_hist(); g = R.gen(seed + 7)
    for k, s in enumerate(range(0, n, chunk)):
        m = min(chunk, n - s)
        src = R.source_dense(lay, light, m, seed * 1000 + k)
        for b_, o, wd, tau in G.object_exits(body, src['p'], src['face'], -src['om'], g):
            f1, u1, v1, _ = G.room_hit(o, wd, None)
            ok1 = f1 >= 0
            o2, d2, wr, _ = lambert(body, torch.where(ok1, f1, torch.zeros_like(f1)), u1, v1, g, 'miss_S')
            f2, u2, v2, _ = G.room_hit(o2, d2, None)
            G.deposit(h, f2, u2, v2, src['phi'] * (m / n) * tau * wr * ok1.to(DT))
    return h


def ref_b2(body, light, n, seed, chunk=1 << 21):
    h = G.new_hist(); g = R.gen(seed + 7)
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        o, d, phi = emitter_rays(light, m, g)
        phi = phi * (m / n)
        f0, u0, v0 = direct_room(body, o, d)
        ok0 = f0 >= 0
        o1, d1, wr, (hit, tS, fS) = lambert(body, torch.where(ok0, f0, torch.zeros_like(f0)), u0, v0, g, 'hit_S')
        keep = ok0 & (wr > 0)
        if not bool(keep.any()):
            continue
        Pe = o1[keep] + tS[keep][:, None] * d1[keep]
        for b_, oo, ww, tau in G.object_exits(body, Pe, fS[keep], d1[keep], g):
            f3, u3, v3, _ = G.room_hit(oo, ww, None)
            G.deposit(h, f3, u3, v3, (phi * wr)[keep] * tau)
    return h


# ------------------------------------------------------------------------------------------------ job
def bud(scale):
    return {k: (max(1 << 14, int(v * scale)) if k != 'M_D1' else max(16, int(v * scale))) for k, v in BUDB.items()}


def build_ops(body, lays, rep, scale=1.0):
    """Every operator of Stage B for construction replicate rep (A / B). Returns (ops, meta)."""
    b = J.scaled(scale); BB = bud(scale)
    ops, meta = {}, {}
    t0 = time.time()
    # T_S: Stage A seeds / budgets (identical to the Stage A operators)
    for lv, layv in lays.items():
        cf = [(0, 0, l) for l in GRID[lv]] + ([RUNG, DESC_RUNG] if lv == 'E' else [])
        o, _ = P.construct(body, layv, b['M'][lv], E.seed121('cons', f'{OBJ}/{lv}/{rep}', 0), cf, cell_chunk=J.chunk_for(b['M'][lv]))
        for k, op in o.items():
            ops[('TS', lv) + k] = op
    meta['TS_secs'] = time.time() - t0; t0 = time.time()
    levels = sorted({l for v in GRID.values() for l in v})
    for l in levels:
        cf = [(0, 0, l)] + ([(RUNG[1], RUNG[1], l), (DESC_RUNG[1], DESC_RUNG[1], l)] if l == RUNG[2] else [])
        for k, op in construct_room(body, 'rr', l, cf, BB['NS_ROOM'], seedB('cons', f'rr/{l}/{rep}', 0)).items():
            ops[('RR',) + k] = op
        for k, op in construct_room(body, 'd2', l, cf, BB['NS_ROOM'], seedB('cons', f'd2/{l}/{rep}', 0)).items():
            ops[('D2',) + k] = op
    meta['room_secs'] = time.time() - t0; t0 = time.time()
    for lv, layv in lays.items():
        for l in GRID[lv]:
            ops[('ARS', lv, 0, 0, l)] = construct_ars(body, layv, l, 0, 0, BB['NS_ARS'], seedB('cons', f'ars/{lv}/{l}/{rep}', 0))
    for rg in (RUNG, DESC_RUNG):
        ops[('ARS', 'E', rg[1], rg[0], rg[2])] = construct_ars(body, lays['E'], rg[2], rg[1], rg[0], BB['NS_ARS'],
                                                               seedB('cons', f'ars/E/{rg[2]}/{rg[1]}{rg[0]}/{rep}', 0))
    meta['ars_secs'] = time.time() - t0; t0 = time.time()
    cf = [(0, 0, l) for l in GRID['E']] + [RUNG, DESC_RUNG]
    for k, op in construct_d1(body, lays['E'], BB['M_D1'], seedB('cons', f'd1/{rep}', 0), cf, cell_chunk=J.chunk_for(BB['M_D1'])).items():
        ops[('D1', 'E') + k] = op
    meta['d1_secs'] = time.time() - t0
    meta['bytes'] = {'/'.join(map(str, k)): op.nbytes() for k, op in ops.items()}
    return ops, meta


def chains():
    """Arm -> (scenario, list of operator keys applied in order, input kind). Input kinds: 'obj<d>' object moments of degree d,
    'room<l>_<d>' room moments of the B2 source at level l, degree d."""
    A = {}
    for nm, rg in (('C11_2', RUNG), ('C22_2', DESC_RUNG)):
        din, dout, l = rg
        A[f'B1/SEQ_{nm}'] = [('TS', 'E', din, dout, l), ('RR', dout, dout, l)], f'obj{din}', 'E'
        A[f'B1/DIR_{nm}'] = [('D1', 'E', din, dout, l)], f'obj{din}', 'E'
        A[f'B2/SEQ_{nm}'] = [('ARS', 'E', dout, din, l), ('TS', 'E', din, dout, l)], f'room{l}_{dout}', 'E'
        A[f'B2/DIR_{nm}'] = [('D2', dout, dout, l)], f'room{l}_{dout}', 'E'
    for lv, ls in GRID.items():
        for l in ls:
            A[f'B1/GSEQ_{lv}_{l}'] = [('TS', lv, 0, 0, l), ('RR', 0, 0, l)], 'obj0', lv
            A[f'B2/GSEQ_{lv}_{l}'] = [('ARS', lv, 0, 0, l), ('TS', lv, 0, 0, l)], f'room{l}_0', lv
    for l in GRID['E']:
        A[f'B1/GDIR_{l}'] = [('D1', 'E', 0, 0, l)], 'obj0', 'E'
        A[f'B2/GDIR_{l}'] = [('D2', 0, 0, l)], f'room{l}_0', 'E'
    return A


def run(out, split='heldout', nlights=None, scale=1.0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f'logB_{split}.txt', 'a')

    def log(s):
        line = f'[{time.strftime("%H:%M:%S")}] {s}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    body = E.body_of(OBJ)
    shape, c, kind, levels, prim = E.OBJECTS[OBJ]
    lays = {lv: LY.ObjectLayout(shape, c, lv) for lv in levels}
    Ls = E.lights(split)[:nlights] if nlights else E.lights(split)
    todo = [li for li in range(len(Ls)) if not (out / f'B_{split}_{li:03d}.npz').exists()]
    if not todo:
        log('all light files exist'); return
    BB = bud(scale)
    CTX = {}
    for li in todo:
        light = Ls[li]; t0 = time.time()
        res = {}
        Q = {roi: E.queries(OBJ, roi, light, E.NQ, E.seed121('query', f'{OBJ}/{split}/{roi}', li)) for roi in E.ROIS[OBJ]
             if E.roi_applies(OBJ, roi, light)}
        for roi, (f, u, v) in Q.items():
            res[f'q/{roi}'] = torch.stack([f.to(DT), u, v], 1).cpu().numpy().astype(np.float32)
        for sc, fn, nref in (('B1', lambda s: ref_b1(body, lays['E'], light, BB['NREF_B1'], s), 'NREF_B1'),
                             ('B2', lambda s: ref_b2(body, light, BB['NREF_B2'], s), 'NREF_B2')):
            hA = fn(seedB('ref', f'{sc}/{split}', 2 * li)); hB = fn(seedB('ref', f'{sc}/{split}', 2 * li + 1))
            res[f'{sc}/ref_flux'] = np.array([float(hA.sum()), float(hB.sum())])
            fa, fb = R.field(hA), R.field(hB)
            if li == 0:
                res[f'img/{sc}/REF'] = 0.5 * (floor_img(fa) + floor_img(fb))
            for roi, (f, u, v) in Q.items():
                res[f'{sc}/REF/{roi}/A'] = R.lookup(fa, f, u, v).cpu().numpy(); res[f'{sc}/REF/{roi}/B'] = R.lookup(fb, f, u, v).cpu().numpy()
        srcP = R.source_practical(lays['E'], light, E.seed121('src', f'{OBJ}/{split}', li))
        g = R.gen(seedB('src', f'B2/{split}', li))
        o, d, phi = emitter_rays(light, BB['NSRC_B2'], g)
        f0, u0, v0 = direct_room(body, o, d)
        room_src = {'f': f0.cpu(), 'u': u0.cpu(), 'v': v0.cpu(), 'phi': phi.cpu()}
        CTX[li] = dict(res=res, Q=Q, srcP={k: (v.cpu() if torch.is_tensor(v) else v) for k, v in srcP.items()}, room=room_src)
        log(f'light {li} references + sources {time.time() - t0:.1f} s')
    arms = chains()
    meta = {}
    for rep in 'AB':
        torch.cuda.reset_peak_memory_stats()
        ops, m = build_ops(body, lays, rep, scale)
        m['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        meta[rep] = m
        log(f'operators {rep}: {json.dumps({k: v for k, v in m.items() if k != "bytes"})}')
        for li in todo:
            ctx = CTX[li]; res = ctx['res']
            srcP = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in ctx['srcP'].items()}
            rs = {k: v.to(DEV) for k, v in ctx['room'].items()}
            for arm, (keys, kin, lv) in arms.items():
                sc = arm.split('/')[0]
                t1 = time.time()
                if kin.startswith('obj'):
                    x = P.encode(lays[lv], srcP, int(kin[3:]))
                else:
                    l, dd = kin[4:].split('_')
                    x = encode_room(rs['f'], rs['u'], rs['v'], rs['phi'], int(l), int(dd))
                inter = []
                for k in keys:
                    op = ops[k]
                    nout = lays[k[1]].NCELL if k[0] == 'ARS' else R.n_room_cells(op.lev)
                    x = gapply(op, x, nout)
                    inter.append(int(x.numel()) * 4)
                lev_out = ops[keys[-1]].lev; dout = ops[keys[-1]].dout
                h = P.paint(x, lev_out, dout)
                t2 = time.time()
                f = R.field(h)
                if li == 0:
                    im = floor_img(f)
                    res[f'img/{arm}'] = im if rep == 'A' else 0.5 * (res[f'img/{arm}'] + im)
                for roi, (fq, u, v) in ctx['Q'].items():
                    res[f'{arm}/{roi}/{rep}'] = R.lookup(f, fq, u, v).cpu().numpy()
                ns = P.neg_stats(h)
                res[f'neg/{arm}/{rep}'] = np.array([ns['neg_flux'], ns['abs_flux'], ns['sum_flux']])
                res[f'time/{arm}/{rep}'] = np.array([t2 - t1])
                res[f'state/{arm}/{rep}'] = np.array(inter)
            del srcP, rs
        del ops
        torch.cuda.empty_cache()
    (out / f'metaB_{split}.json').write_text(json.dumps({'ops': meta, 'budget': BB, 'scale': scale, 'arms': {k: [list(map(str, x)) for x in v[0]] for k, v in arms.items()}},
                                                        indent=1, default=str))
    for li in todo:
        J.atomic_savez(out / f'B_{split}_{li:03d}.npz', **CTX[li]['res'])
    log(f'wrote {len(todo)} light files')


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'heldout', int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != '0' else None,
        float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
