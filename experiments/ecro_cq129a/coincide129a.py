"""WL129A coincident-surface detection (CPU, numpy): pairs of triangles that occupy the same physical surface region.

A ray that meets two such triangles finds them at the same hit distance to within the float32 resolution of the tracer, so which
one the acceleration structure reports is decided by its traversal order. That order changes whenever the structure is rebuilt
(any geometry update), which is the receiver-label instability measured in WL129A Experiment III.

Pair rule (symmetric; evaluated on the posed geometry exactly as the renderer holds it, float32 vertices, float64 arithmetic):
  parallel   |n_a . n_b| >= 1 - PAR_EPS                       (either orientation: same-facing or back-to-back)
  separation every vertex of b within DELTA of the plane of a, and every vertex of a within DELTA of the plane of b
  overlap    the area of a ∩ b (b projected onto the plane of a, exact convex clipping in float64) exceeds
             OVERLAP_REL * min(area_a, area_b)       (excludes edge- or vertex-adjacent triangles of one surface)
DELTA = 2 ulp32(L), L = the diagonal of the scene's bounding box: surfaces closer than this along a ray are below the float32
resolution of the hit distance anywhere in the scene. PAR_EPS and OVERLAP_REL are fixed constants (see protocol).

Candidate generation: triangles are hashed into a uniform grid (cell H) by their bounding boxes; triangles whose box spans more
than MAX_CELLS cells are tested against every triangle with a vectorised plane filter instead. Within a grid cell all pairs are
tested (plane filter first, overlap clip last).
"""
import numpy as np

PAR_EPS = 1e-6
OVERLAP_REL = 1e-9
SAT_REL = 1e-9
H = 0.02
MAX_CELLS = 4096


def ulp32(x):
    return float(np.spacing(np.float32(x)))


def delta_for(V_all):
    lo = np.min([v.min(0) for v in V_all], 0); hi = np.max([v.max(0) for v in V_all], 0)
    L = float(np.linalg.norm(hi - lo))
    return 2.0 * ulp32(L), L


def _clip2(poly, a, b):
    """Clip convex polygon poly [k,2] by the half-plane left of the directed edge a->b (inclusive)."""
    out = []
    k = len(poly)
    ex, ey = b[0] - a[0], b[1] - a[1]
    side = lambda p: ex * (p[1] - a[1]) - ey * (p[0] - a[0])
    for i in range(k):
        p, q = poly[i], poly[(i + 1) % k]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def _area2d(P):
    if len(P) < 3:
        return 0.0
    s = 0.0
    for i in range(len(P)):
        x0, y0 = P[i]; x1, y1 = P[(i + 1) % len(P)]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def overlap_area(Ta, Tb, n):
    """Area of the intersection of triangles Ta, Tb [3,3] projected onto the plane with normal n."""
    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = e - n * (n @ e); u /= np.linalg.norm(u); v = np.cross(n, u)
    pa = [(float(p @ u), float(p @ v)) for p in Ta]; pb = [(float(p @ u), float(p @ v)) for p in Tb]
    # orient both counter-clockwise
    def ccw(P):
        s = (P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[2][0] - P[0][0]) * (P[1][1] - P[0][1])
        return P if s > 0 else [P[0], P[2], P[1]]
    pa, pb = ccw(pa), ccw(pb)
    poly = pb
    for i in range(3):
        poly = _clip2(poly, pa[i], pa[(i + 1) % 3])
        if len(poly) < 3:
            return 0.0
    return _area2d(poly)


def _pair_filter(A, B, n, d, area, V, delta):
    """Vectorised plane / parallel filter for candidate index pairs (A, B)."""
    par = np.abs((n[A] * n[B]).sum(1)) >= 1 - PAR_EPS
    A, B = A[par], B[par]
    distB = np.abs(np.einsum('ij,ikj->ik', n[A], V[B]) - d[A][:, None]).max(1)
    distA = np.abs(np.einsum('ij,ikj->ik', n[B], V[A]) - d[B][:, None]).max(1)
    ok = (distB <= delta) & (distA <= delta)
    A, B = A[ok], B[ok]
    if not len(A):
        return A, B
    # 2D separating-axis prefilter on the plane of a: the pair survives only if the projections overlap by more than
    # SAT_REL * (longest edge of the pair) on all six edge normals (edge- or vertex-adjacent triangles touch, depth ~ 0)
    nA = n[A]
    e = np.eye(3)[np.argmin(np.abs(nA), 1)]
    u = e - nA * (nA * e).sum(1, keepdims=True); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(nA, u)
    pa = np.stack([np.einsum('ikj,ij->ik', V[A], u), np.einsum('ikj,ij->ik', V[A], v)], -1)     # [m,3,2]
    pb = np.stack([np.einsum('ikj,ij->ik', V[B], u), np.einsum('ikj,ij->ik', V[B], v)], -1)
    L = np.maximum(np.linalg.norm(pa[:, [1, 2, 0]] - pa, axis=2).max(1), np.linalg.norm(pb[:, [1, 2, 0]] - pb, axis=2).max(1))
    depth = np.full(len(A), np.inf)
    for P in (pa, pb):
        for k in range(3):
            ed = P[:, (k + 1) % 3] - P[:, k]
            ax = np.stack([-ed[:, 1], ed[:, 0]], 1)
            ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-300)
            sa = np.einsum('ikj,ij->ik', pa, ax); sb = np.einsum('ikj,ij->ik', pb, ax)
            dep = np.minimum(sa.max(1), sb.max(1)) - np.maximum(sa.min(1), sb.min(1))
            depth = np.minimum(depth, dep)
    ok = depth > SAT_REL * L
    return A[ok], B[ok]


def detect(Vs, Fs, delta, log=None, focus=None):
    """Vs, Fs: per-object vertex [n,3] float64 (renderer values) and faces. Returns pairs [m,2] of global triangle ids (a < b),
    with their overlap areas and the triangle tables used. focus: optional boolean mask over global triangles; only pairs with at
    least one focus triangle are generated (incremental update after a rigid move of the focus objects)."""
    log = log or (lambda *a: None)
    off = np.concatenate([[0], np.cumsum([len(F) for F in Fs])])
    V = np.concatenate([Vv[F] for Vv, F in zip(Vs, Fs)])                 # [T,3,3]
    cr = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    good = area > 0
    n = cr / np.maximum(2 * area, 1e-300)[:, None]
    d = (n * V[:, 0]).sum(1)
    # cell range padded by delta, so two triangles within delta of each other across a cell plane share a cell
    lo = np.floor((V.min(1) - delta) / H).astype(np.int64); hi = np.floor((V.max(1) + delta) / H).astype(np.int64)
    span = np.prod(hi - lo + 1, 1)
    big = np.nonzero(good & (span > MAX_CELLS))[0]
    small = np.nonzero(good & (span <= MAX_CELLS))[0]
    # grid entries for small triangles
    cnt = span[small]
    rep = np.repeat(small, cnt)
    r = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ext = (hi - lo + 1)[rep]
    cz = r % ext[:, 2]; cy = (r // ext[:, 2]) % ext[:, 1]; cx = r // (ext[:, 2] * ext[:, 1])
    cell = lo[rep] + np.stack([cx, cy, cz], 1)
    key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
    order = np.lexsort((rep, cell[:, 2], cell[:, 1], cell[:, 0]))
    cell, rep = cell[order], rep[order]
    newg = np.ones(len(rep), bool); newg[1:] = np.any(cell[1:] != cell[:-1], 1)
    gstart = np.nonzero(newg)[0]; gend = np.concatenate([gstart[1:], [len(rep)]])
    gsize = gend - gstart
    del key
    pairs = []
    multi = np.nonzero(gsize > 1)[0]
    log('coincide: triangles', len(V), 'small', len(small), 'big', len(big), 'grid entries', len(rep), 'multi cells', len(multi),
        'max cell', int(gsize.max()) if len(gsize) else 0)
    # pairs per cell, processed in batches of cells with bounded pair counts
    batchA, batchB, tot = [], [], 0
    def flush():
        if not batchA:
            return
        A = np.concatenate(batchA); B = np.concatenate(batchB)
        A, B = _pair_filter(A, B, n, d, area, V, delta)
        if len(A):
            pairs.append(np.stack([np.minimum(A, B), np.maximum(A, B)], 1))
        batchA.clear(); batchB.clear()
    for g in multi:
        ids = rep[gstart[g]:gend[g]]
        if focus is not None and not focus[ids].any():
            continue
        i, j = np.triu_indices(len(ids), 1)
        if focus is not None:
            fm = focus[ids[i]] | focus[ids[j]]
            i, j = i[fm], j[fm]
        batchA.append(ids[i]); batchB.append(ids[j]); tot += len(i)
        if tot > 2_000_000:
            flush(); tot = 0
    flush()
    # big triangles against everything
    tmin, tmax = V.min(1), V.max(1)
    gidx = np.nonzero(good)[0]
    for b in big:
        m = np.all(tmin[gidx] <= tmax[b] + delta, 1) & np.all(tmax[gidx] >= tmin[b] - delta, 1)
        cand = gidx[m]
        cand = cand[cand != b]
        if focus is not None and not focus[b]:
            cand = cand[focus[cand]]
        A, B = _pair_filter(np.full(len(cand), b), cand, n, d, area, V, delta)
        if len(A):
            pairs.append(np.stack([np.minimum(A, B), np.maximum(A, B)], 1))
    P = np.unique(np.concatenate(pairs), axis=0) if pairs else np.zeros((0, 2), np.int64)
    # overlap areas
    ov = np.array([overlap_area(V[a], V[b], n[a]) for a, b in P]) if len(P) else np.zeros(0)
    keep = ov > OVERLAP_REL * np.minimum(area[P[:, 0]], area[P[:, 1]]) if len(P) else np.zeros(0, bool)
    log('coincide: plane-filtered pairs', len(P), 'overlapping', int(keep.sum()))
    tri_obj = np.searchsorted(off, np.arange(len(V)), side='right') - 1
    return dict(pairs=P[keep], overlap=ov[keep], tri_obj=tri_obj, off=off, n=n, area=area, V=V,
                orientation=np.sign((n[P[keep][:, 0]] * n[P[keep][:, 1]]).sum(1)) if len(P) else np.zeros(0))


def renderer_vertices(objs, poses):
    """Posed vertices exactly as ctx129.ScenePoser writes them (float32(V R^T + t) for moved objects), as float64."""
    out = []
    for o, (R, t) in zip(objs, poses):
        moved = not (np.array_equal(R, np.eye(3)) and not np.any(t))
        out.append((o.V @ R.T + t).astype(np.float32).astype(np.float64) if moved else o.V)
    return out
