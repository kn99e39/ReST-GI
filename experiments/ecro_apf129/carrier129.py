"""WL129 spatial carriers (numpy only): B0 historical world grid, B1 object-local persistent copy of the B0 support, A1 adaptive
object-local partition. Every carrier exposes the same patch tables as mesh102.MeshGeom (PC, PN, PT, PB, PAREA, POBJ, PSIDE, PCOS,
sampling pieces T_V0 / T_E1 / T_E2 / T_CDF / P_TOFF / P_TCNT) so the unchanged pt114a sampling statements consume them.

Object frame: the T0 (as loaded) world frame of each object. A rigid pose (R, t) maps object -> world: x_w = R x_o + t; the identity
pose is T0. B1 and A1 tables are stored in the object frame and transformed by `world(poses)`; B0 is rebuilt from the posed mesh.

Patch semantics (C1): a patch is a set of exact surface pieces (fan triangles of convex clipped polygons) of one object and one optical
side; pieces of one triangle partition it, so coverage and unique ownership are exact up to float64 clipping. Lookup structures are
search indices for that set, not its definition.

A1 rule (frozen in protocol129.json; summary): per object, a top-down binary partition of the object's surface. Region error
  e(R) = sum_s a_s * w_s * |x_s - xbar_R|^2  +  MU * sum_s a_s * |n_s - nbar_R|^2,   w_s = sum_sides 1 / ell_side(x_s)^2
over area-uniform surface samples s (area a_s), with ell the source-independent coupling length (harmonic mean of the distances of
cosine-distributed probe rays from the sample, clamped to [ELL_MIN, ELL_MAX]) at T0. The candidate splits of a region are planes
x . a >= b (a in the three object axes and the weighted principal axis; b the SSE-optimal position snapped into a gap) and one
normal-space plane n . v >= c (v the principal axis of normal variation; c snapped into a gap of the triangle normals). The greedy
loop repeatedly applies the split with the largest error reduction until the object-summed patch count reaches the budget (the B1
count). Spatial splits clip triangles exactly; normal splits move whole triangles. The partition is fitted once at T0 and kept.
"""
import heapq
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_p = str(Path(__file__).resolve().parent.parent / 'ecro_lr3_102')
if _p not in sys.path:
    sys.path.insert(0, _p)
import mesh102 as MG  # noqa: E402

CELL = MG.CELL


# ---------------------------------------------------------------------------------------------------------------- objects
@dataclass
class Obj:
    sid: str
    V: np.ndarray          # [n,3] float64 object frame (= T0 world)
    F: np.ndarray          # [m,3] int64
    two: bool
    emit: bool
    VN: np.ndarray = None  # vertex normals (object frame) or None
    closed: bool = field(init=False)

    def __post_init__(self):
        self.closed = MG.closed(self.F)

    @property
    def sides(self):
        return [1] + ([-1] if (self.two and not self.closed) else [])


def objects_from_scene(scene, mi):
    out = []
    for s in scene.shapes():
        p = mi.traverse(s)
        V = np.asarray(p['vertex_positions'], np.float64).reshape(-1, 3)
        F = np.asarray(p['faces'], np.int64).reshape(-1, 3)
        two = bool(int(s.bsdf().flags()) & int(mi.BSDFFlags.BackSide))
        vn = None
        if 'vertex_normals' in p and len(p['vertex_normals']) == V.size:
            vn = np.asarray(p['vertex_normals'], np.float64).reshape(-1, 3)
        out.append(Obj(s.id(), V, F, two, bool(s.is_emitter()), vn))
    return out


def identity_poses(n):
    return [(np.eye(3), np.zeros(3)) for _ in range(n)]


def posed_meshes(objs, poses):
    """mesh102.mesh_arrays-style tuples of the posed geometry (shape handle None)."""
    out = []
    for o, (R, t) in zip(objs, poses):
        out.append((None, o.sid, o.V @ R.T + t, o.F, o.two, o.emit))
    return out


def face_normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    return cr / np.maximum(2 * ar, 1e-300)[:, None], ar


# ---------------------------------------------------------------------------------------------------------------- tables
class Tables:
    """Patch tables in one frame (object frame for B1 / A1, world for B0), mesh102 field names."""
    kind = 'tables'

    def finish(self, PC, PN, PT, PB, PA, POBJ, PSIDE, PCOS, pv0, pe1, pe2, pa, ppid, ptri):
        self.N = len(PC)
        self.PC, self.PN, self.PT, self.PB = (np.asarray(x, np.float64).reshape(-1, 3) for x in (PC, PN, PT, PB))
        self.PAREA = np.asarray(PA, np.float64); self.POBJ = np.asarray(POBJ, np.int64); self.PSIDE = np.asarray(PSIDE, np.int64)
        self.PCOS = np.asarray(PCOS, np.float64)
        self.PMAT = np.arange(self.N, dtype=np.int64)
        order = np.argsort(ppid, kind='stable')
        self.T_V0, self.T_E1, self.T_E2 = pv0[order], pe1[order], pe2[order]
        ta = pa[order]; tp = ppid[order]
        self.T_PID = tp; self.T_TRI = ptri[order]; self.T_A = ta
        cnt = np.bincount(tp, minlength=self.N)
        self.P_TOFF = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64); self.P_TCNT = cnt.astype(np.int64)
        cs = np.cumsum(ta); start = np.repeat(cs[self.P_TOFF] - ta[self.P_TOFF], cnt)
        self.T_CDF = (cs - start) / np.repeat(self.PAREA, cnt)
        self.T_CDF[self.P_TOFF + cnt - 1] = 1.0
        assert self.N < 32768, 'int16 patch ids'


def patch_tables_from_groups(objs, piece_obj, piece_group, pv0, pe1, pe2, pa, ptri, group_obj, tab):
    """Groups (object-level regions) -> one patch per (group, side). Frame as mesh102 (n = area-weighted mean face normal,
    t = the frame axis least aligned with n projected off n), in the object frame."""
    ng = len(group_obj)
    tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
    fn_all = np.concatenate([face_normals(o.V, o.F)[0] for o in objs])
    nrm = fn_all[ptri]
    pcen = pv0 + (pe1 + pe2) / 3
    # group sums
    A = np.bincount(piece_group, weights=pa, minlength=ng)
    C = np.stack([np.bincount(piece_group, weights=pa * pcen[:, k], minlength=ng) for k in range(3)], 1) / A[:, None]
    NS = np.stack([np.bincount(piece_group, weights=pa * nrm[:, k], minlength=ng) for k in range(3)], 1)
    PC, PN, PT, PB, PA, POBJ, PSIDE, PCOS = [], [], [], [], [], [], [], []
    g2p = np.full((ng, 2), -1, np.int64)
    for side_slot, side in enumerate((1, -1)):
        for g in range(ng):
            o = objs[group_obj[g]]
            if side not in o.sides:
                continue
            n, t, b = MG.frame(side * NS[g])
            g2p[g, side_slot] = len(PC)
            PC.append(C[g]); PN.append(n); PT.append(t); PB.append(b); PA.append(A[g]); POBJ.append(group_obj[g]); PSIDE.append(side)
            PCOS.append(np.nan)
    PCOS = np.array(PCOS)
    # mean cos to patch normal (per side)
    for side_slot, side in enumerate((1, -1)):
        m = g2p[piece_group, side_slot] >= 0
        pid = g2p[piece_group[m], side_slot]
        PNa = np.asarray(PN)
        cs = np.bincount(pid, weights=pa[m] * np.einsum('ij,ij->i', side * nrm[m], PNa[pid]), minlength=len(PC))
        sel = np.unique(pid)
        PCOS[sel] = cs[sel] / np.asarray(PA)[sel]
    # pieces per side
    P_v0, P_e1, P_e2, P_a, P_pid, P_tri = [], [], [], [], [], []
    for side_slot in range(2):
        m = g2p[piece_group, side_slot] >= 0
        P_v0.append(pv0[m]); P_e1.append(pe1[m]); P_e2.append(pe2[m]); P_a.append(pa[m]); P_pid.append(g2p[piece_group[m], side_slot])
        P_tri.append(ptri[m])
    tab.finish(PC, PN, PT, PB, PA, POBJ, PSIDE, PCOS, *(np.concatenate(x) for x in (P_v0, P_e1, P_e2, P_a, P_pid, P_tri)))
    tab.G2P = g2p
    tab.GROUP_OBJ = np.asarray(group_obj, np.int64)
    tab.TRI_OFF = tri_off
    return tab


def transform_tables(tab, objs, poses):
    """World view of object-frame tables at the given poses (new Tables object; same ids)."""
    R = np.stack([p[0] for p in poses]); t = np.stack([p[1] for p in poses])
    w = Tables()
    w.__dict__.update({k: v for k, v in tab.__dict__.items()})
    po = tab.POBJ
    rot = lambda X, oid: np.einsum('nij,nj->ni', R[oid], X)
    w.PC = rot(tab.PC, po) + t[po]
    w.PN, w.PT, w.PB = rot(tab.PN, po), rot(tab.PT, po), rot(tab.PB, po)
    to = po[tab.T_PID]
    w.T_V0 = rot(tab.T_V0, to) + t[to]
    w.T_E1, w.T_E2 = rot(tab.T_E1, to), rot(tab.T_E2, to)
    w.frame_name = 'world'
    return w


# ---------------------------------------------------------------------------------------------------------------- B0 / B1
class B0:
    """The historical mesh102 world grid of the posed geometry (rebuilt per pose; ids not persistent)."""
    kind = 'B0'

    def __init__(self, objs, poses=None, cell=CELL):
        poses = poses or identity_poses(len(objs))
        self.geom = MG.MeshGeom(posed_meshes(objs, poses), cell)


def tables_from_meshgeom(g):
    """Copy a MeshGeom's patch / piece tables into a Tables (frame = the frame it was built in)."""
    tab = Tables()
    for k in ('N', 'PC', 'PN', 'PT', 'PB', 'PAREA', 'POBJ', 'PSIDE', 'PCOS', 'PMAT', 'T_V0', 'T_E1', 'T_E2', 'T_CDF', 'P_TOFF',
              'P_TCNT', 'FACE_OBJ', 'FACE_CLS', 'KEYS', 'KFRONT', 'KBACK', 'CMIN', 'CDIM', 'NOBJ', 'cell'):
        setattr(tab, k, getattr(g, k))
    tab.T_PID = np.repeat(np.arange(g.N), g.P_TCNT)
    a = 0.5 * np.linalg.norm(np.cross(g.T_E1, g.T_E2), axis=1)
    tab.T_A = a
    return tab


class B1:
    """B0's T0 support owned in object frames. Lookup: the B0 key evaluated at the hit's object-frame position (identical to B0 at
    T0). Patch ids, pieces, frames and areas are fixed at T0 and carried by the poses."""
    kind = 'B1'

    def __init__(self, objs, cell=CELL):
        self.geom = MG.MeshGeom(posed_meshes(objs, identity_poses(len(objs))), cell)
        self.tab = tables_from_meshgeom(self.geom)
        self.tab.frame_name = 'object'
        # piece -> source triangle is needed for the ownership audit: recompute by re-running the clip bookkeeping cheaply
        self.tab.T_TRI = _b0_piece_triangles(objs, self.geom, cell)

    def lookup_np(self, objs, oid, tri_local, x_obj, front):
        """CPU reference of the GPU lookup: (object, triangle, object-frame point, front flag) -> patch id (-1 none)."""
        g = self.geom
        tri_g = self.tab_tri_offset(objs)[oid] + tri_local
        cls = g.FACE_CLS[tri_g]
        c0 = np.floor(x_obj / g.cell).astype(np.int64)
        ax = cls // 2
        pid = np.full(len(oid), -1, np.int64)
        found = np.zeros(len(oid), bool)
        for dz in (0, -1, 1):
            c = c0.copy(); c[np.arange(len(c)), ax] += dz
            inside = np.all((c - g.CMIN >= 0) & (c - g.CMIN < g.CDIM), 1)
            code = g.encode(oid, cls, np.where(inside[:, None], c, g.CMIN))
            pos = np.clip(np.searchsorted(g.KEYS, code), 0, len(g.KEYS) - 1)
            hit = inside & (g.KEYS[pos] == code) & ~found
            pf = np.where(front, g.KFRONT[pos], g.KBACK[pos])
            pid = np.where(hit, pf, pid); found |= hit
        return pid

    @staticmethod
    def tab_tri_offset(objs):
        return np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])


def _b0_piece_triangles(objs, g, cell):
    """Source triangle (global index) of every mesh102 sampling piece, in MeshGeom's piece order (patch-sorted).
    Re-runs the deterministic mesh102 piece generation (same statements) to recover the face index per piece."""
    tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
    T_P, T_F = [], []
    base = 0
    for oi, o in enumerate(objs):
        V, F = o.V, o.F
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(b - a, c - a); ar = 0.5 * np.linalg.norm(cr, axis=1)
        nrm = cr / np.maximum(2 * ar, 1e-30)[:, None]
        axx = np.argmax(np.abs(nrm), 1)
        cls = (2 * axx + (nrm[np.arange(len(F)), axx] > 0)).astype(np.int64)
        tri = np.stack([a, b, c], 1)
        lo = np.floor(tri.min(1) / cell).astype(np.int64); hi = np.floor(tri.max(1) / cell).astype(np.int64)
        single = np.all(lo == hi, 1) & (ar > 0)
        pf, pc = [np.nonzero(single)[0]], [lo[single]]
        for fi in np.nonzero(~single & (ar > 0))[0]:
            for P in MG.cell_pieces(tri[fi], cell):
                cc = np.floor(P.mean(0) / cell).astype(np.int64)
                for j in range(1, len(P) - 1):
                    A = 0.5 * np.linalg.norm(np.cross(P[j] - P[0], P[j + 1] - P[0]))
                    if A > 0:
                        pf.append(np.array([fi])); pc.append(cc[None])
        pf, pc = np.concatenate(pf), np.concatenate(pc)
        key = np.concatenate([cls[pf][:, None], pc], 1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        for side in o.sides:
            T_P.append(base + inv); T_F.append(tri_off[oi] + pf)
            base += len(uk)
    tp, tf = np.concatenate(T_P), np.concatenate(T_F)
    order = np.argsort(tp, kind='stable')
    assert np.array_equal(tp[order], np.repeat(np.arange(g.N), g.P_TCNT)), 'B0 piece bookkeeping differs from mesh102'
    return tf[order]


# ---------------------------------------------------------------------------------------------------------------- A1
@dataclass
class A1Config:
    mu: float = 1.0
    ell_min: float = 0.01
    ell_max: float = 4.0
    ell_power: float = 2.0       # positional weight w = 1 / clip(ell)^ell_power per side
    ell_rays: int = 32
    samples_per_patch: int = 256
    min_samples_object: int = 64
    min_samples_leaf: int = 8
    pos_gap: float = 1e-6        # m, gap required between sample projections around a spatial split
    plane_avoid: float = 1e-5    # m, a spatial split may not lie this close to the plane of a parallel triangle in the region
    normal_gap: float = 1e-4     # gap required between triangle normal projections around a normal split
    sampler: str = 'lattice'     # 'lattice' (tessellation independent) or 'cdf' (area-CDF stratified; superseded)
    cone_deg: float = 54.7356    # admissibility: every triangle normal within this angle of the leaf's area-weighted normal
                                 # (= the half-angle bound of B0's dominant-axis face class, arccos(1/sqrt(3))); a leaf that
                                 # violates it is split in normal space before any error-driven split
    seed: int = 129001


def sample_surface(objs, counts, seed):
    """Area-uniform samples per object: (obj, tri_local, x [n,3], n [n,3], a [n]) with a = object area / count."""
    rng = np.random.default_rng(seed)
    O, T, X, Nn, Aw = [], [], [], [], []
    for oi, (o, m) in enumerate(zip(objs, counts)):
        fn, ar = face_normals(o.V, o.F)
        cdf = np.cumsum(ar); tot = cdf[-1]
        u = (np.arange(m) + rng.random(m)) / m * tot          # stratified over the cumulative area
        ti = np.minimum(np.searchsorted(cdf, u, side='right'), len(ar) - 1)
        r1, r2 = rng.random(m), rng.random(m)
        s1 = np.sqrt(r1)
        b0, b1 = 1 - s1, s1 * (1 - r2)
        a_, b_, c_ = o.V[o.F[ti, 0]], o.V[o.F[ti, 1]], o.V[o.F[ti, 2]]
        X.append(b0[:, None] * a_ + b1[:, None] * b_ + (1 - b0 - b1)[:, None] * c_)
        O.append(np.full(m, oi)); T.append(ti); Nn.append(fn[ti]); Aw.append(np.full(m, tot / m))
    return np.concatenate(O), np.concatenate(T), np.concatenate(X), np.concatenate(Nn), np.concatenate(Aw)


def _hash01(*keys):
    """Deterministic uniform [0,1) from integer keys (splitmix64 chain, vectorised)."""
    M = np.uint64(0xFFFFFFFFFFFFFFFF)
    h = np.zeros(np.broadcast(*keys).shape, np.uint64)
    with np.errstate(over='ignore'):
        for k in keys:
            h = h ^ (np.asarray(k).astype(np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2)))
            z = h
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = (z ^ (z >> np.uint64(31))) & M
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def sample_surface_lattice(objs, counts, seed, chunk=200000):
    """Tessellation-independent area samples. Each triangle is assigned to its dominant normal axis k; the surface of that class is
    sampled at the points where lines parallel to k through a jittered object-frame lattice (spacing h_o, jitter a hash of the
    lattice index) cross it. A sample's area weight is h_o^2 / |n_k| (exact projection measure). The set of samples depends only on
    the physical surface, the object's area and the seed; samples are returned in a canonical order (object, axis, lattice index,
    depth), so any per-sample randomness keyed on the order is tessellation independent too.
    Returns (obj, tri_local, x [n,3], n [n,3], a [n])."""
    O, T, X, Nn, Aw, KEY = [], [], [], [], [], []
    for oi, (o, m) in enumerate(zip(objs, counts)):
        fn, ar = face_normals(o.V, o.F)
        good = ar > 0
        ax = np.argmax(np.abs(fn), 1)
        cbar = float((ar[good] * np.abs(fn[good, ax[good]])).sum() / max(ar[good].sum(), 1e-300))
        h = np.sqrt(max(ar.sum(), 1e-300) * cbar / max(m, 1))
        for k in range(3):
            tri = np.nonzero(good & (ax == k))[0]
            if not len(tri):
                continue
            i1, i2 = (k + 1) % 3, (k + 2) % 3
            for c0 in range(0, len(tri), chunk):
                tt = tri[c0:c0 + chunk]
                P = o.V[o.F[tt]]                                   # [t,3,3]
                A2, B2 = P[..., i1] / h, P[..., i2] / h              # lattice units
                a0, a1 = np.floor(A2.min(1)).astype(np.int64), np.floor(A2.max(1)).astype(np.int64)
                b0, b1 = np.floor(B2.min(1)).astype(np.int64), np.floor(B2.max(1)).astype(np.int64)
                na, nb = a1 - a0 + 1, b1 - b0 + 1
                cnt = na * nb
                rep = np.repeat(np.arange(len(tt)), cnt)
                r = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                ia = a0[rep] + r // nb[rep]; ib = b0[rep] + r % nb[rep]
                pa = ia + _hash01(seed, oi, k, ia, ib, 1); pb = ib + _hash01(seed, oi, k, ia, ib, 2)
                # barycentric inside test in the projected plane (half-open on edges)
                x0, y0 = A2[rep, 0], B2[rep, 0]
                ex1, ey1 = A2[rep, 1] - x0, B2[rep, 1] - y0
                ex2, ey2 = A2[rep, 2] - x0, B2[rep, 2] - y0
                det = ex1 * ey2 - ex2 * ey1
                px, py = pa - x0, pb - y0
                u = (px * ey2 - py * ex2) / det; v = (ex1 * py - ey1 * px) / det
                inside = (u >= 0) & (v >= 0) & (u + v < 1)
                if not inside.any():
                    continue
                rep, ia, ib, u, v = rep[inside], ia[inside], ib[inside], u[inside], v[inside]
                Pp = P[rep]
                x = Pp[:, 0] + u[:, None] * (Pp[:, 1] - Pp[:, 0]) + v[:, None] * (Pp[:, 2] - Pp[:, 0])
                ti = tt[rep]
                O.append(np.full(len(ti), oi)); T.append(ti); X.append(x); Nn.append(fn[ti])
                Aw.append(np.full(len(ti), h * h) / np.abs(fn[ti, k]))
                KEY.append(np.stack([np.full(len(ti), oi), np.full(len(ti), k), ia, ib], 1).astype(np.float64))
                KEY[-1] = np.concatenate([KEY[-1], x[:, k:k + 1]], 1)
    if not O:
        z = np.zeros((0, 3))
        return np.zeros(0, np.int64), np.zeros(0, np.int64), z, z, np.zeros(0)
    O, T, X, Nn, Aw, KEY = (np.concatenate(v) for v in (O, T, X, Nn, Aw, KEY))
    order = np.lexsort((np.round(KEY[:, 4], 9), KEY[:, 3], KEY[:, 2], KEY[:, 1], KEY[:, 0]))
    return O[order], T[order], X[order], Nn[order], Aw[order]


def _sse_prefix(proj, w, X, a, Nn, mu):
    """For samples sorted by proj: error of the left part [0, i) and right part [i, n) for every i (vectorised prefix sums)."""
    order = np.argsort(proj, kind='stable')
    p = proj[order]; ww = w[order]; Xs = X[order]; aa = a[order]; Ns = Nn[order]
    c = lambda v: np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, 0)])
    W = c(ww); WX = c(ww[:, None] * Xs); WXX = c(ww * (Xs * Xs).sum(1))
    A = c(aa); AN = c(aa[:, None] * Ns); ANN = c(aa * (Ns * Ns).sum(1))
    tot = lambda P: P[-1]

    def err(Wp, WXp, WXXp, Ap, ANp, ANNp):
        e = WXXp - (WXp * WXp).sum(-1) / np.maximum(Wp, 1e-300)
        e += mu * (ANNp - (ANp * ANp).sum(-1) / np.maximum(Ap, 1e-300))
        return np.maximum(e, 0.0)
    left = err(W, WX, WXX, A, AN, ANN)
    right = err(tot(W) - W, tot(WX) - WX, tot(WXX) - WXX, tot(A) - A, tot(AN) - AN, tot(ANN) - ANN)
    return order, p, left, right


def region_error(w, X, a, Nn, mu):
    W = w.sum(); xb = (w[:, None] * X).sum(0) / max(W, 1e-300)
    A = a.sum(); nb = (a[:, None] * Nn).sum(0) / max(A, 1e-300)
    return float((w * ((X - xb) ** 2).sum(1)).sum() + mu * (a * ((Nn - nb) ** 2).sum(1)).sum())


def clip_triangles(V0, E1, E2, a, b):
    """Split triangles (v0, e1, e2) by the plane x . a = b. Returns (below, above) as (v0, e1, e2, src_index) fan triangles;
    a triangle wholly on one side (centroid rule for coplanar ones) is passed through unchanged."""
    P = np.stack([V0, V0 + E1, V0 + E2], 1)                   # [n,3,3]
    d = P @ a - b                                             # [n,3]
    cen = d.mean(1)
    pos = (d >= 0).all(1) | ((np.abs(d) < 1e-15).all(1) & (cen >= 0))
    neg = (d <= 0).all(1) & ~pos
    cut = ~(pos | neg)
    out = {False: [], True: []}
    idx = np.arange(len(V0))
    out[True].append((V0[pos], E1[pos], E2[pos], idx[pos]))
    out[False].append((V0[neg], E1[neg], E2[neg], idx[neg]))
    for i in np.nonzero(cut)[0]:
        poly = P[i]; dd = d[i]
        lo, hi = [], []
        for k in range(3):
            p, q, dp, dq = poly[k], poly[(k + 1) % 3], dd[k], dd[(k + 1) % 3]
            if dp <= 0:
                lo.append(p)
            if dp >= 0:
                hi.append(p)
            if (dp < 0 < dq) or (dq < 0 < dp):
                x = p + (q - p) * (dp / (dp - dq))
                lo.append(x); hi.append(x)
        for side, L in ((False, lo), (True, hi)):
            for j in range(1, len(L) - 1):
                e1, e2 = L[j] - L[0], L[j + 1] - L[0]
                if np.linalg.norm(np.cross(e1, e2)) > 0:
                    out[side].append((L[0][None], e1[None], e2[None], np.array([i])))
    cat = lambda L: tuple(np.concatenate([x[k] for x in L]) if L else np.zeros((0, 3)) for k in range(3)) + \
        (np.concatenate([x[3] for x in L]).astype(np.int64) if L else np.zeros(0, np.int64),)
    return cat(out[False]), cat(out[True])


TIE = 1e-9          # relative gain margin: candidates or regions within it are treated as tied (deterministic, order-based)


def _sig(g, digits=9):
    """Gain rounded to `digits` significant digits (heap key), so float-level noise cannot reorder near-tied regions."""
    if g <= 0 or not np.isfinite(g):
        return g
    e = np.floor(np.log10(g))
    return float(np.round(g / 10 ** e, digits - 1) * 10 ** e)


class A1:
    """Adaptive object-local partition (see module docstring). Build with the T0 coupling lengths of the samples."""
    kind = 'A1'

    def __init__(self, objs, n_target, ell_fn, cfg=None, log=None):
        cfg = cfg or A1Config()
        self.cfg = cfg
        log = log or (lambda *a: None)
        areas = np.array([face_normals(o.V, o.F)[1].sum() for o in objs])
        M = cfg.samples_per_patch * n_target
        counts = np.maximum(cfg.min_samples_object, np.round(M * areas / areas.sum())).astype(np.int64)
        sampler = sample_surface_lattice if cfg.sampler == 'lattice' else sample_surface
        so, st, sx, sn, sa = sampler(objs, counts, cfg.seed)
        self.samples = dict(obj=so, tri=st, x=sx, n=sn, a=sa)
        ell = ell_fn(so, sx, sn)                              # {side: [n]} coupling lengths (T0)
        sw = np.zeros(len(sx))
        for side, e in ell.items():
            has = np.array([side in objs[k].sides for k in so])
            sw += np.where(has, 1.0 / np.clip(e, cfg.ell_min, cfg.ell_max) ** cfg.ell_power, 0.0)
        self.samples['w'] = sw
        self.samples['ell'] = ell
        # nodes
        self.nodes = []                                       # dict(type, a, b, left, right, group, obj)
        tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
        fn_all = np.concatenate([face_normals(o.V, o.F)[0] for o in objs])
        self.fn_all = fn_all
        regions = {}
        heap = []
        npatch = 0
        for oi, o in enumerate(objs):
            m = np.nonzero(so == oi)[0]
            tris = np.arange(len(o.F))
            A_ = face_normals(o.V, o.F)[1]
            keep = A_ > 0
            V0 = o.V[o.F[keep, 0]]; E1 = o.V[o.F[keep, 1]] - V0; E2 = o.V[o.F[keep, 2]] - V0
            nid = self._new_node(oi)
            regions[nid] = dict(obj=oi, s=m, V0=V0, E1=E1, E2=E2, tri=tri_off[oi] + tris[keep])
            npatch += len(o.sides)
            self._push(heap, nid, regions[nid], sw, sx, sa, sn, objs)
        self.roots = list(range(len(objs)))
        assert npatch <= n_target, f'budget below one patch per (object, side): {npatch} > {n_target}'
        nsplit = 0
        deferred = []
        while heap and npatch < n_target:
            gain, nid, spec = heapq.heappop(heap)
            r = regions[nid]
            add = len(objs[r['obj']].sides)
            if npatch + add > n_target:
                deferred.append((gain, nid, spec)); continue
            L, Rr = self._apply(nid, r, spec, sx, sn)
            del regions[nid]
            for child in (L, Rr):
                cid = self._new_node(r['obj'])
                regions[cid] = child
                self._push(heap, cid, child, sw, sx, sa, sn, objs)
                if child is L:
                    self.nodes[nid]['left'] = cid
                else:
                    self.nodes[nid]['right'] = cid
            npatch += add; nsplit += 1
            if nsplit % 2000 == 0:
                log(f'A1 splits {nsplit} patches {npatch}/{n_target}')
            if deferred and npatch < n_target:
                for d_ in deferred:
                    heapq.heappush(heap, d_)
                deferred = []
        self.n_split = nsplit
        self.n_patch = npatch
        # leaves -> groups, pieces
        gid = 0
        pv0, pe1, pe2, pa, ptri, pgroup, gobj = [], [], [], [], [], [], []
        for nid, r in sorted(regions.items()):
            self.nodes[nid]['group'] = gid
            pv0.append(r['V0']); pe1.append(r['E1']); pe2.append(r['E2']); ptri.append(r['tri'])
            pa.append(0.5 * np.linalg.norm(np.cross(r['E1'], r['E2']), axis=1)); pgroup.append(np.full(len(r['V0']), gid))
            gobj.append(r['obj']); gid += 1
        pv0, pe1, pe2, pa, ptri, pgroup = (np.concatenate(x) for x in (pv0, pe1, pe2, pa, ptri, pgroup))
        ok = pa > 0
        pobj = np.asarray(gobj)[pgroup]
        self.tab = patch_tables_from_groups(objs, pobj[ok], pgroup[ok], pv0[ok], pe1[ok], pe2[ok], pa[ok], ptri[ok], gobj, Tables())
        self.tab.frame_name = 'object'
        # triangle fast path: a triangle whose pieces lie in one group maps directly; else traverse from the object root
        ntri = len(fn_all)
        first = np.full(ntri, -1, np.int64)
        tg = np.stack([ptri[ok], pgroup[ok]], 1)
        tg = np.unique(tg, axis=0)
        cnt = np.bincount(tg[:, 0], minlength=ntri)
        first[tg[:, 0]] = tg[:, 1]
        multi = cnt > 1
        self.TRI_GROUP = np.where(multi, -1, first)          # -1: split triangle (traverse); a zero-area triangle keeps -1 too
        self.TRI_SPLIT = multi
        self._flatten()

    # -------------------------------------------------------------- tree helpers
    def _new_node(self, oi):
        self.nodes.append(dict(type=0, a=np.zeros(3), b=0.0, left=-1, right=-1, group=-1, obj=oi))
        return len(self.nodes) - 1

    def _push(self, heap, nid, r, sw, sx, sa, sn, objs):
        spec = self._best_split(r, sw, sx, sa, sn)
        if spec is not None:
            heapq.heappush(heap, (-_sig(spec['gain']), nid, spec))

    def _best_split(self, r, sw, sx, sa, sn):
        cfg = self.cfg
        s = r['s']
        forced = self._cone_split(r)
        if forced is not None:
            return forced
        if len(s) < 2 * cfg.min_samples_leaf:
            return None
        w = sw[s] * sa[s]; X = sx[s]; a = sa[s]; Nn = sn[s]
        e0 = region_error(w, X, a, Nn, cfg.mu)
        if e0 <= 0:
            return None
        best = None
        # spatial directions: 3 axes + weighted principal axis
        xb = (w[:, None] * X).sum(0) / w.sum()
        Cv = ((X - xb) * w[:, None]).T @ (X - xb)
        ev, evec = np.linalg.eigh(Cv)
        dirs = [np.eye(3)[k] for k in range(3)] + [evec[:, -1]]
        # planes of the region's triangles (for plane avoidance)
        fn = np.cross(r['E1'], r['E2']); fl = np.linalg.norm(fn, axis=1); fn = fn / np.maximum(fl, 1e-300)[:, None]
        for dvec in dirs:
            spec = self._scan(dvec, X @ dvec, w, X, a, Nn, e0, kind=1)
            if spec is None:
                continue
            par = np.abs(fn @ dvec) > 0.9999
            if par.any():
                offs = r['V0'][par] @ dvec
                if np.any(np.abs(offs - spec['b']) < cfg.plane_avoid):
                    continue
            if best is None or spec['gain'] > best['gain'] * (1 + TIE):     # near-ties keep the earlier candidate (axis first)
                best = spec
        # normal-space direction
        nb = (a[:, None] * Nn).sum(0) / a.sum()
        Cn = ((Nn - nb) * a[:, None]).T @ (Nn - nb)
        evn, vecn = np.linalg.eigh(Cn)
        if evn[-1] > 1e-12:
            v = vecn[:, -1]
            spec = self._scan(v, Nn @ v, w, X, a, Nn, e0, kind=2)
            if spec is not None:
                tproj = self.fn_all[r['tri']] @ v
                if np.min(np.abs(tproj - spec['b'])) >= cfg.normal_gap and (best is None or spec['gain'] > best['gain'] * (1 + TIE)):
                    best = spec
        return best

    def _cone_split(self, r):
        """Mandatory normal-space split of a leaf whose triangle normals leave the admissible cone (exact, triangle based).
        Direction: an eigenvector of the area-weighted normal covariance; threshold: the gap that minimises the area-weighted
        normal SSE of the two parts. Ranked before every error-driven split."""
        cfg = self.cfg
        if not len(r['tri']):
            return None
        nrm = self.fn_all[r['tri']]
        a = 0.5 * np.linalg.norm(np.cross(r['E1'], r['E2']), axis=1)
        nb = (a[:, None] * nrm).sum(0)
        ln = np.linalg.norm(nb)
        if ln > 1e-12 and np.min(nrm @ (nb / ln)) >= np.cos(np.radians(cfg.cone_deg)):
            return None
        C = ((nrm - nb / a.sum()) * a[:, None]).T @ (nrm - nb / a.sum())
        _, vec = np.linalg.eigh(C)
        best = None
        for k in (2, 1, 0):
            v = vec[:, k]
            t = nrm @ v
            o = np.argsort(t, kind='stable'); ts = t[o]; aa = a[o]; nn = nrm[o]
            cA = np.concatenate([[0.0], np.cumsum(aa)])
            cN = np.concatenate([np.zeros((1, 3)), np.cumsum(aa[:, None] * nn, 0)])
            # SSE = sum a|n|^2 - |sum a n|^2 / sum a, with |n| = 1
            i = np.arange(1, len(ts))
            ok = (ts[1:] - ts[:-1]) > cfg.normal_gap
            if not ok.any():
                continue
            i = i[ok]
            left = cA[i] - (cN[i] ** 2).sum(1) / np.maximum(cA[i], 1e-300)
            rN = cN[-1] - cN[i]; rA = cA[-1] - cA[i]
            right = rA - (rN ** 2).sum(1) / np.maximum(rA, 1e-300)
            j = int(np.argmin(left + right))
            sse = float(left[j] + right[j])
            if best is None or sse < best[0]:
                best = (sse, v, 0.5 * (ts[i[j] - 1] + ts[i[j]]))
        if best is None:
            raise RuntimeError('cone violation without a separable normal gap')
        return dict(type=2, a=np.asarray(best[1], np.float64), b=float(best[2]), gain=1e30, forced=True)

    def _scan(self, dvec, proj, w, X, a, Nn, e0, kind):
        cfg = self.cfg
        order, p, left, right = _sse_prefix(proj, w, X, a, Nn, cfg.mu)
        n = len(p)
        i = np.arange(n + 1)
        gap = cfg.pos_gap if kind == 1 else cfg.normal_gap
        ok = (i >= cfg.min_samples_leaf) & (i <= n - cfg.min_samples_leaf)
        gaps = np.zeros(n + 1, bool); gaps[1:n] = (p[1:] - p[:-1]) > gap
        ok &= gaps
        if not ok.any():
            return None
        tot = np.where(ok, left + right, np.inf)
        k = int(np.argmin(tot))
        gain = e0 - tot[k]
        if not gain > 0:
            return None
        return dict(type=kind, a=np.asarray(dvec, np.float64), b=0.5 * (p[k - 1] + p[k]), gain=float(gain))

    def _apply(self, nid, r, spec, sx, sn):
        nd = self.nodes[nid]
        nd['type'], nd['a'], nd['b'] = spec['type'], spec['a'], spec['b']
        s = r['s']
        if spec['type'] == 1:
            right_s = sx[s] @ spec['a'] >= spec['b']
            (v0l, e1l, e2l, il), (v0r, e1r, e2r, ir) = clip_triangles(r['V0'], r['E1'], r['E2'], spec['a'], spec['b'])
            L = dict(obj=r['obj'], s=s[~right_s], V0=v0l, E1=e1l, E2=e2l, tri=r['tri'][il])
            R_ = dict(obj=r['obj'], s=s[right_s], V0=v0r, E1=e1r, E2=e2r, tri=r['tri'][ir])
        else:
            right_s = sn[s] @ spec['a'] >= spec['b']
            tr = self.fn_all[r['tri']] @ spec['a'] >= spec['b']
            L = dict(obj=r['obj'], s=s[~right_s], V0=r['V0'][~tr], E1=r['E1'][~tr], E2=r['E2'][~tr], tri=r['tri'][~tr])
            R_ = dict(obj=r['obj'], s=s[right_s], V0=r['V0'][tr], E1=r['E1'][tr], E2=r['E2'][tr], tri=r['tri'][tr])
        return L, R_

    def _flatten(self):
        n = len(self.nodes)
        self.NODE_TYPE = np.array([d['type'] for d in self.nodes], np.int32)
        self.NODE_A = np.array([d['a'] for d in self.nodes], np.float64)
        self.NODE_B = np.array([d['b'] for d in self.nodes], np.float64)
        self.NODE_L = np.array([d['left'] for d in self.nodes], np.int32)
        self.NODE_R = np.array([d['right'] for d in self.nodes], np.int32)
        self.NODE_G = np.array([d['group'] for d in self.nodes], np.int32)
        self.ROOT = np.array(self.roots, np.int32)
        # depth
        depth = np.zeros(n, np.int32)
        for i in range(n):
            for c in (self.NODE_L[i], self.NODE_R[i]):
                if c >= 0:
                    depth[c] = depth[i] + 1
        self.MAXDEPTH = int(depth.max()) if n else 0

    def lookup_np(self, objs, oid, tri_local, x_obj, front):
        tri_off = np.concatenate([[0], np.cumsum([len(o.F) for o in objs])[:-1]])
        tg = tri_off[oid] + tri_local
        grp = self.TRI_GROUP[tg].copy()
        need = np.nonzero(grp < 0)[0]
        node = self.ROOT[oid[need]].copy()
        nrm = self.fn_all[tg[need]]
        x = x_obj[need]
        for _ in range(self.MAXDEPTH + 1):
            t = self.NODE_TYPE[node]
            inner = t > 0
            if not inner.any():
                break
            val = np.where(t == 1, np.einsum('ij,ij->i', x, self.NODE_A[node]), np.einsum('ij,ij->i', nrm, self.NODE_A[node]))
            go = val >= self.NODE_B[node]
            nxt = np.where(go, self.NODE_R[node], self.NODE_L[node])
            node = np.where(inner, nxt, node)
        grp[need] = self.NODE_G[node]
        side_slot = np.where(front, 0, 1)
        pid = np.where(grp >= 0, self.tab.G2P[np.maximum(grp, 0), side_slot], -1)
        return pid

    def metadata_bytes(self):
        return int(self.NODE_TYPE.nbytes + self.NODE_A.astype(np.float32).nbytes + self.NODE_B.astype(np.float32).nbytes
                   + self.NODE_L.nbytes + self.NODE_R.nbytes + self.NODE_G.nbytes + self.TRI_GROUP.astype(np.int32).nbytes
                   + self.tab.G2P.astype(np.int32).nbytes)
