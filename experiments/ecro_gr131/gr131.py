"""WL131 core: geometry-driven relation discovery (R3) and relation-local adaptive quadrature (R4).

Carrier-independent. A carrier adapter supplies, per transport patch p (persistent B1-Q / WL86 identity):
  object id, leaf geometry (posed points: AABB, bounding sphere), oriented normal cone, area, and the receiver frame (t, b, n).
Nothing here changes a patch, a bin, a support, the H2 consumer or the relation statement; WL131 only chooses WHICH relation
rays a receiver patch traces (the per-ray offsets (u0, u1) on the patch and (bin, u2, u3) in the bin) and their quadrature
weights in the native measure (cos theta d omega over the receiver hemisphere, patch-mean over the receiver area).

Identities (contract C1): transport patch id p (carrier), hierarchy node id (object, local node index; topology built once
from the canonical T0 layout and refit at every pose), relation record (receiver p, node id), sample id (receiver p, pass,
bin or technique, stratum j). Random numbers of a sample are a counter-based hash of (seed, sample id, dimension), so an
unchanged sample id reproduces the same ray at any pose and in any batch order.

Discovery (R3, one mechanism): per receiver, level-synchronous traversal of every object's node hierarchy with two exact
conservative culls only:
  plane   : sup_{y in node AABB} y . n_p <= inf_{x in p} x . n_p           (no relation ray of p can reach the node)
  facing  : angle(a_s, u) - beta_s - delta >= pi/2                          (every node surface faces away from every point of p)
            a_s, beta_s node normal cone; u, delta the direction cone from the node sphere to the receiver sphere
No visibility test (potential connectivity is not visibility), no distance cut, no size cut. A per-receiver record cap M
(predeclared) turns the remaining internal nodes of an over-full receiver into unresolved node records (still conservative,
still counted, never dropped).

Quadrature:
  R3 (simple)  : n_b = 1 + LR(K - 64, c_b) rays in bin b, c_b = sum over records of k_r * rho_{r,b} (k_r leaves under the record,
                 rho_{r,b} the fraction of the record's direction footprint in bin b, in solid-angle measure). Each bin is cut
                 into n_b equal-solid-angle cells and its patch into n_b equal-area cells, paired by a hashed permutation; one
                 jittered ray per cell; weight z * dOmega_b / n_b (the native weight when n_b = 8).
  R4 (relation-local, two-pass): pass 1 = R3 at K/2 (pilot; KEPT in the estimator with fixed weight 1/2); pass 2 = K/2 rays from a
                 multi-sample mixture (balance heuristic) of a defensive per-bin technique and relation-local techniques that
                 sample uniformly inside a relation's direction footprint; technique selection and counts use only pass-1 hit
                 identities and distances (source independent). Pass 2 is conditionally unbiased given pass 1, so the fixed-weight
                 average 1/2 (pass1 + pass2) is unbiased.
"""
import math

import numpy as np
import torch

NB, NZ, NPHI = 64, 4, 16
DOMEGA = 2 * math.pi / NB
TWO_PI = 2 * math.pi
MASK64 = (1 << 64) - 1


# --------------------------------------------------------------------------------------------------------- counter hash RNG
def _mix(x):
    """splitmix64 finaliser on uint64 numpy arrays (wrapping)."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def hash_u01(seed, *keys):
    """Deterministic uniform float32 in [0, 1) from integer keys (numpy arrays broadcast). 24-bit mantissa."""
    with np.errstate(over="ignore"):
        h = _mix(np.uint64(seed & MASK64) + np.uint64(0x9E3779B97F4A7C15))
        for k in keys:
            h = _mix(h ^ (np.asarray(k).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)))
    return ((h >> np.uint64(40)).astype(np.float64) * (1.0 / (1 << 24))).astype(np.float32)


# --------------------------------------------------------------------------------------------------------- proxies
class Proxies:
    """Per-patch proxies (numpy float64): obj [N], lo/hi [N,3] AABB, c [N,3] sphere centre, r [N], cone axis a [N,3],
    half-angle beta [N], area [N], frame t/b/n [N,3], recv_min [N] = inf over the patch of x . n_p (posed)."""

    def __init__(self, obj, lo, hi, c, r, a, beta, area, t, b, n, recv_min):
        self.obj = np.asarray(obj, np.int64)
        self.lo, self.hi, self.c, self.r = lo, hi, c, r
        self.a, self.beta, self.area = a, beta, area
        self.t, self.b, self.n, self.recv_min = t, b, n, recv_min
        self.N = len(self.obj)


def merge_cones(axes, halves, weights):
    """Conservative cone containing every (axis, half-angle) cone: axis = normalised weighted mean; half-angle = max over
    members of angle(axis, a_i) + beta_i (pi if the mean is degenerate)."""
    m = (axes * weights[:, None]).sum(0)
    nm = np.linalg.norm(m)
    if nm < 1e-9:
        return np.array([0.0, 0.0, 1.0]), math.pi
    m = m / nm
    ang = np.arccos(np.clip(axes @ m, -1, 1)) + halves
    return m, float(min(math.pi, ang.max()))


def cone_of_normals(nrm, margin=0.0):
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
    return merge_cones(nrm, np.zeros(len(nrm)), np.ones(len(nrm)))[0], None


# --------------------------------------------------------------------------------------------------------- hierarchy
class Hierarchy:
    """Per-object binary BVH over the object's patches. Topology from the canonical layout (object-frame / T0 centroids,
    median split on the longest axis, ties by patch id); bounds refit from the posed proxies (refit()). Node id = global
    index into the node arrays; nodes of object o are [ROOT[o], ...). Leaves hold exactly one patch."""

    def __init__(self, obj, c_canon):
        obj = np.asarray(obj, np.int64)
        self.objects = np.unique(obj)
        L, R, LEAF, OBJ = [], [], [], []
        roots = {}

        def build(ids):
            k = len(L)
            L.append(-1); R.append(-1); LEAF.append(-1); OBJ.append(int(obj[ids[0]]))
            if len(ids) == 1:
                LEAF[k] = int(ids[0])
                return k
            pts = c_canon[ids]
            ax = int(np.argmax(pts.max(0) - pts.min(0)))
            order = ids[np.lexsort((ids, pts[:, ax]))]
            h = len(order) // 2
            lk = build(order[:h]); rk = build(order[h:])
            L[k] = lk; R[k] = rk
            return k

        import sys
        sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
        for o in self.objects:
            roots[int(o)] = build(np.flatnonzero(obj == o))
        self.L, self.R = np.array(L, np.int64), np.array(R, np.int64)
        self.LEAF, self.NOBJ = np.array(LEAF, np.int64), np.array(OBJ, np.int64)
        self.ROOTS = np.array([roots[int(o)] for o in self.objects], np.int64)
        self.M = len(self.L)
        # post-order for refit (children before parents)
        order, stack = [], [(int(r), False) for r in self.ROOTS]
        while stack:
            k, done = stack.pop()
            if done or self.LEAF[k] >= 0:
                order.append(k)
                continue
            stack.append((k, True)); stack.append((int(self.R[k]), False)); stack.append((int(self.L[k]), False))
        self.POST = np.array(order, np.int64)
        self.KLEAF = np.zeros(self.M, np.int64)
        for k in self.POST:
            self.KLEAF[k] = 1 if self.LEAF[k] >= 0 else self.KLEAF[self.L[k]] + self.KLEAF[self.R[k]]

    def leaf_ranges(self):
        """lpos [N patches] DFS leaf position; nlo / nhi [M] the node's leaf-position range (subtree membership test)."""
        if hasattr(self, "_lr"):
            return self._lr
        npatch = int(self.LEAF.max()) + 1
        lpos = np.full(npatch, -1, np.int64); nlo = np.zeros(self.M, np.int64); nhi = np.zeros(self.M, np.int64)
        pos = 0
        for k in self.POST:                       # post-order visits leaves left to right
            if self.LEAF[k] >= 0:
                lpos[self.LEAF[k]] = pos; nlo[k] = nhi[k] = pos; pos += 1
            else:
                nlo[k] = nlo[self.L[k]]; nhi[k] = nhi[self.R[k]]
        self._lr = (lpos, nlo, nhi)
        return self._lr

    def refit(self, px):
        M = self.M
        lo = np.zeros((M, 3)); hi = np.zeros((M, 3)); c = np.zeros((M, 3)); r = np.zeros(M)
        a = np.zeros((M, 3)); beta = np.zeros(M); area = np.zeros(M)
        for k in self.POST:
            p = self.LEAF[k]
            if p >= 0:
                lo[k], hi[k], c[k], r[k] = px.lo[p], px.hi[p], px.c[p], px.r[p]
                a[k], beta[k], area[k] = px.a[p], px.beta[p], px.area[p]
                continue
            l_, r_ = self.L[k], self.R[k]
            lo[k] = np.minimum(lo[l_], lo[r_]); hi[k] = np.maximum(hi[l_], hi[r_])
            c[k] = 0.5 * (lo[k] + hi[k])
            r[k] = max(np.linalg.norm(c[l_] - c[k]) + r[l_], np.linalg.norm(c[r_] - c[k]) + r[r_])
            a[k], beta[k] = merge_cones(np.stack([a[l_], a[r_]]), np.array([beta[l_], beta[r_]]),
                                        np.array([area[l_], area[r_]]) + 1e-30)
            area[k] = area[l_] + area[r_]
        return dict(lo=lo, hi=hi, c=c, r=r, a=a, beta=beta, area=area)


# --------------------------------------------------------------------------------------------------------- discovery
def discover(px, H, nodes, receivers, cap, dev, chunk=1 << 22, objects=None):
    """Records of the given receivers (torch, on dev). objects: restrict the traversal to these object roots (used by the
    selective update). Returns dict with recv [R], node [R], unresolved [R] bool, and statistics; records sorted by
    (receiver, node). Every receiver also reports `touched` objects (objects whose root passed both culls)."""
    T = lambda x, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=dt)
    rec = T(receivers, torch.long)
    n_p, c_p, r_p, m_p = T(px.n), T(px.c), T(px.r), T(px.recv_min)
    lo, hi, c_s, r_s = T(nodes["lo"]), T(nodes["hi"]), T(nodes["c"]), T(nodes["r"])
    a_s, b_s = T(nodes["a"]), T(nodes["beta"])
    Lc, Rc, LEAF, NOBJ = T(H.L, torch.long), T(H.R, torch.long), T(H.LEAF, torch.long), T(H.NOBJ, torch.long)
    roots = H.ROOTS if objects is None else H.ROOTS[np.isin(H.objects, objects)]
    nr = len(receivers)
    fr = torch.arange(nr, device=dev).repeat_interleave(len(roots))
    fn = T(roots, torch.long).repeat(nr)
    stats = dict(visited=0, cull_plane=0, cull_facing=0, accepted_internal=0, leaves=0, unresolved=0, levels=0)
    out_r, out_n, out_u = [], [], []
    count = torch.zeros(nr, device=dev, dtype=torch.long)
    touched = []
    root_set = T(roots, torch.long)
    while len(fr):
        stats["levels"] += 1
        stats["visited"] += int(len(fr))
        keep_all = torch.zeros(len(fr), device=dev, dtype=torch.bool)
        for s0 in range(0, len(fr), chunk):
            sl = slice(s0, s0 + chunk)
            ri, ni = rec[fr[sl]], fn[sl]
            n = n_p[ri]
            # plane: support of the node AABB along n_p
            sup = torch.where(n > 0, hi[ni], lo[ni]).mul(n).sum(1)
            ok_plane = sup > m_p[ri]
            # facing
            d = c_p[ri] - c_s[ni]
            dist = d.norm(dim=1)
            u = d / dist.clamp_min(1e-30)[:, None]
            rad = r_p[ri] + r_s[ni]
            delta = torch.where(dist > rad, torch.asin((rad / dist.clamp_min(1e-30)).clamp(max=1.0)), torch.full_like(dist, math.pi))
            ang = torch.arccos((a_s[ni] * u).sum(1).clamp(-1, 1))
            ok_face = (ang - b_s[ni] - delta) < (math.pi / 2)
            stats["cull_plane"] += int((~ok_plane).sum())
            stats["cull_facing"] += int((ok_plane & ~ok_face).sum())
            keep_all[sl] = ok_plane & ok_face
        fr, fn = fr[keep_all], fn[keep_all]
        is_root = torch.isin(fn, root_set)
        if is_root.any():
            touched.append(torch.stack([fr[is_root], NOBJ[fn[is_root]]], 1))
        leaf = LEAF[fn] >= 0
        # leaves -> records
        out_r.append(fr[leaf]); out_n.append(fn[leaf]); out_u.append(torch.zeros(int(leaf.sum()), device=dev, dtype=torch.bool))
        count += torch.bincount(fr[leaf], minlength=nr)
        stats["leaves"] += int(leaf.sum())
        ir, inn = fr[~leaf], fn[~leaf]
        stats["accepted_internal"] += int(len(ir))
        if not len(ir):
            break
        # cap: expanding one internal node adds one frontier item; items = records + frontier (internal); keep total <= cap
        n_int = torch.bincount(ir, minlength=nr)
        room = (cap - count - n_int).clamp_min(0)
        # best-first inside the level: larger bound solid angle first, ties by node id
        dd = (c_s[inn] - c_p[rec[ir]]).norm(dim=1).clamp_min(1e-9)
        size = (r_s[inn] / dd).clamp(max=1e9)
        key = torch.argsort(inn, stable=True)
        ir2, inn2, sz2 = ir[key], inn[key], size[key]
        key = torch.argsort(-sz2, stable=True)
        ir2, inn2 = ir2[key], inn2[key]
        key = torch.argsort(ir2, stable=True)
        ir2, inn2 = ir2[key], inn2[key]
        start = torch.zeros(nr + 1, device=dev, dtype=torch.long)
        start[1:] = torch.cumsum(torch.bincount(ir2, minlength=nr), 0)
        rank = torch.arange(len(ir2), device=dev) - start[ir2]
        expand = rank < room[ir2]
        un_r, un_n = ir2[~expand], inn2[~expand]
        out_r.append(un_r); out_n.append(un_n); out_u.append(torch.ones(len(un_r), device=dev, dtype=torch.bool))
        count += torch.bincount(un_r, minlength=nr)
        stats["unresolved"] += int(len(un_r))
        er, en = ir2[expand], inn2[expand]
        fr = torch.cat([er, er]); fn = torch.cat([Lc[en], Rc[en]])
    r_ = torch.cat(out_r) if out_r else torch.zeros(0, device=dev, dtype=torch.long)
    n_ = torch.cat(out_n) if out_n else torch.zeros(0, device=dev, dtype=torch.long)
    u_ = torch.cat(out_u) if out_u else torch.zeros(0, device=dev, dtype=torch.bool)
    order = torch.argsort(r_ * (H.M + 1) + n_)
    tch = torch.cat(touched) if touched else torch.zeros((0, 2), device=dev, dtype=torch.long)
    stats["records"] = int(len(r_))
    stats["max_records_per_receiver"] = int(count.max()) if nr else 0
    stats["receivers_at_cap"] = int((count >= cap).sum())
    return dict(recv=rec[r_[order]], ri=r_[order], node=n_[order], unresolved=u_[order], stats=stats,
                touched=rec[tch[:, 0]] if len(tch) else rec[:0], touched_obj=tch[:, 1])


# --------------------------------------------------------------------------------------------------------- footprints
def footprints(px, nodes, recs, dev):
    """Conservative direction footprint of every record in its receiver's frame: z-range [z0, z1] (z = cos theta >= 0) and
    phi-range [p0, p0 + pw] (pw = 2 pi: full) with phi in [-pi, pi) as dir_in_bin; plus solid angle of the rectangle and
    the record's leaf count. Empty footprints (cone below the horizon) get z1 <= z0."""
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float64)
    rp, nd = recs["recv"], recs["node"]
    cp, rr = T(px.c)[rp], T(px.r)[rp]
    tt, bb, nn = T(px.t)[rp], T(px.b)[rp], T(px.n)[rp]
    cs, rs = T(nodes["c"])[nd], T(nodes["r"])[nd]
    d = cs - cp
    dist = d.norm(dim=1).clamp_min(1e-30)
    u = d / dist[:, None]
    lx, ly, lz = (u * tt).sum(1), (u * bb).sum(1), (u * nn).sum(1)
    rad = rr + rs
    full = dist <= rad
    alpha = torch.where(full, torch.full_like(dist, math.pi), torch.asin((rad / dist).clamp(max=1.0)))
    th = torch.arccos(lz.clamp(-1, 1))
    thmin = (th - alpha).clamp_min(0.0)
    thmax = (th + alpha).clamp(max=math.pi / 2)
    z0 = torch.cos(thmax).clamp_min(0.0)
    z1 = torch.cos(thmin)
    z0 = torch.where(full, torch.zeros_like(z0), z0)
    z1 = torch.where(full, torch.ones_like(z1), z1)
    pole = (th - alpha) <= 0
    phc = torch.atan2(ly, lx)
    sa = torch.sin(th).clamp_min(1e-12)
    hw = torch.where(pole | full | (torch.sin(alpha) >= sa), torch.full_like(th, math.pi),
                     torch.asin((torch.sin(alpha) / sa).clamp(max=1.0)))
    pw = (2 * hw).clamp(max=TWO_PI)
    p0 = torch.where(pw >= TWO_PI, torch.full_like(phc, -math.pi), phc - hw)
    p0 = torch.remainder(p0 + math.pi, TWO_PI) - math.pi
    empty = (thmin >= math.pi / 2) | (z1 <= z0)
    omega = (z1 - z0).clamp_min(0) * pw
    k = torch.as_tensor(recs["kleaf"], device=dev, dtype=torch.float64) if "kleaf" in recs else None
    return dict(z0=z0, z1=z1, p0=p0, pw=pw, omega=torch.where(empty, torch.zeros_like(omega), omega), empty=empty, k=k,
                dist=dist, rad=rad)


def _phi_overlap(p0, pw, q0, q1):
    """Length of [p0, p0 + pw] (wrapping on the circle, pw <= 2 pi) intersected with [q0, q1] (q0 < q1 inside [-pi, pi])."""
    tot = torch.zeros_like(p0)
    for sh in (-TWO_PI, 0.0, TWO_PI):
        a = p0 + sh
        tot = tot + (torch.minimum(a + pw, q1) - torch.maximum(a, q0)).clamp_min(0)
    return torch.minimum(tot, pw)


def bin_weights(fp, recs, n_recv, dev, chunk=1 << 20):
    """c[p, b] = sum_r k_r * rho_{r,b}: rho = fraction of the record footprint's solid angle inside bin b.
    Deterministic and subset-independent: per-record contributions are elementwise (GPU), the per-receiver sum is a
    sequential numpy reduceat over the receiver's records in (receiver, node) order, so a receiver's c is bitwise the same
    whichever receiver set is computed (needed for selective = fresh rebuild). Returns a torch float64 [n_recv, 64]."""
    ri_t = recs["ri"]
    ri = ri_t.cpu().numpy()
    assert np.all(np.diff(ri) >= 0), "records must be sorted by receiver"
    out = np.zeros((n_recv, NB))
    if not len(ri):
        return torch.as_tensor(out, device=dev)
    rstart = np.searchsorted(ri, np.arange(n_recv + 1))
    zl = [torch.tensor(iz / NZ, device=dev, dtype=torch.float64) for iz in range(NZ + 1)]
    ql = [torch.tensor(ip * TWO_PI / NPHI - math.pi, device=dev, dtype=torch.float64) for ip in range(NPHI + 1)]
    r0 = 0
    while r0 < n_recv:                                   # chunks aligned to receiver boundaries
        r1 = int(np.searchsorted(rstart, rstart[r0] + chunk, side="right")) - 1
        r1 = min(max(r1, r0 + 1), n_recv)
        s0, s1 = int(rstart[r0]), int(rstart[r1])
        if s1 > s0:
            sl = slice(s0, s1)
            z0, z1, p0, pw = fp["z0"][sl], fp["z1"][sl], fp["p0"][sl], fp["pw"][sl]
            om = fp["omega"][sl].clamp_min(1e-300); emp = fp["empty"][sl]; k = fp["k"][sl]
            con = torch.zeros((s1 - s0, NB), device=dev, dtype=torch.float64)
            for iz in range(NZ):
                dz = (torch.minimum(z1, zl[iz + 1]) - torch.maximum(z0, zl[iz])).clamp_min(0)
                for ip in range(NPHI):
                    ov = _phi_overlap(p0, pw, ql[ip], ql[ip + 1])
                    rho = torch.where(emp, torch.zeros_like(dz), dz * ov / om)
                    con[:, iz * NPHI + ip] = k * rho
            con = con.cpu().numpy()
            loc = rstart[r0:r1] - s0
            has = rstart[r0 + 1:r1 + 1] > rstart[r0:r1]
            out[r0:r1][has] = np.add.reduceat(con, loc[has], axis=0)   # segments between receivers that have records
        r0 = r1
    return torch.as_tensor(out, device=dev)


def apportion(total, w, floor=1):
    """Largest-remainder apportionment of `total` integers over rows of w [n, B] with a floor per entry: n[b] = floor +
    LR(total - B * floor, w). Rows with zero weight split uniformly. Ties broken by bin index (stable). numpy int64."""
    w = np.asarray(w, np.float64)
    n, B = w.shape
    rest = total - B * floor
    assert rest >= 0
    s = w.sum(1, keepdims=True)
    w = np.where(s > 0, w / np.where(s > 0, s, 1), 1.0 / B)
    q = w * rest
    base = np.floor(q).astype(np.int64)
    left = rest - base.sum(1)
    frac = q - base
    order = np.argsort(-frac, axis=1, kind="stable")
    add = np.zeros_like(base)
    rows = np.arange(n)[:, None]
    rank = np.empty_like(order)
    rank[rows, order] = np.arange(B)[None, :]
    add = (rank < left[:, None]).astype(np.int64)
    out = base + add + floor
    assert np.all(out.sum(1) == total)
    return out


# --------------------------------------------------------------------------------------------------------- equal-measure cells
def cells(n):
    """n equal-area cells of the unit square: rows = round(sqrt(n)), row i gets c_i columns (sum n), row height c_i / n.
    Returns arrays (x0, x1, y0, y1) [n]."""
    rows = max(1, int(round(math.sqrt(n))))
    base, extra = divmod(n, rows)
    cols = [base + (1 if i < extra else 0) for i in range(rows)]
    x0, x1, y0, y1 = [], [], [], []
    y = 0.0
    for c in cols:
        h = c / n
        for j in range(c):
            x0.append(j / c); x1.append((j + 1) / c); y0.append(y); y1.append(y + h)
        y += h
    return np.array(x0), np.array(x1), np.array(y0), np.array(y1)


_CELLS = {}


def cells_cached(n):
    if n not in _CELLS:
        _CELLS[n] = cells(n)
    return _CELLS[n]


def stratified_rays(counts, receivers, seed, pass_id, budget_scale=1.0):
    """R3-type rays: counts [n_recv, 64]. Per (receiver, bin, j < n_b): spatial cell perm(j), angular cell j, jitter from
    hash(seed, receiver, pass, bin, j, dim). Returns dict pid, b, u0, u1, u2, u3, w (= z * dOmega / n_b * budget_scale),
    z, ident (receiver, pass, bin, j) all numpy."""
    cf = np.asarray(counts, np.int64).ravel()           # (receiver, bin) order, as the historical double loop
    pid = np.repeat(np.repeat(np.asarray(receivers, np.int64), NB), cf)
    b = np.repeat(np.tile(np.arange(NB, dtype=np.int64), len(receivers)), cf)
    st = np.cumsum(cf) - cf
    j = np.arange(int(cf.sum()), dtype=np.int64) - np.repeat(st, cf)
    n = np.repeat(cf, cf)
    # angular cell j, spatial cell perm[j]: permutation by sorting hashed keys within (receiver, bin)
    key = hash_u01(seed, pid, pass_id, b, j, 99)
    grp = pid * NB + b
    order = np.lexsort((j, key, grp))
    # rank of each element within its group by key -> spatial cell index
    sidx = np.empty_like(j)
    starts = np.r_[0, np.flatnonzero(np.diff(grp[order])) + 1]
    pos = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    sidx[order] = pos
    u = [hash_u01(seed, pid, pass_id, b, j, d) for d in range(4)]
    a0 = np.empty(len(j)); a1 = np.empty(len(j)); s0 = np.empty(len(j)); s1 = np.empty(len(j))
    for nv in np.unique(n):
        m = n == nv
        x0, x1, y0, y1 = cells_cached(int(nv))
        jc, sc = j[m], sidx[m]
        a0[m] = x0[jc] + (x1[jc] - x0[jc]) * u[2][m]
        a1[m] = y0[jc] + (y1[jc] - y0[jc]) * u[3][m]
        s0[m] = x0[sc] + (x1[sc] - x0[sc]) * u[0][m]
        s1[m] = y0[sc] + (y1[sc] - y0[sc]) * u[1][m]
    clip = lambda x: np.clip(x, 0.0, np.float32(0.99999994)).astype(np.float32)
    u2, u3 = clip(a1), clip(a0)              # u2 (z within the ring) along the row direction, u3 (phi) along the columns
    z = ((b // NPHI) + u2.astype(np.float64)) / NZ
    w = z * DOMEGA / n * budget_scale
    return dict(pid=pid, b=b, u0=clip(s0), u1=clip(s1), u2=u2, u3=u3, w=w, z=z, ident=np.stack([pid, np.full_like(pid, pass_id), b, j], 1))


# --------------------------------------------------------------------------------------------------------- R4 pass 2
def mixture_rays(receivers, tech, n_def, seed, pass_id, weight_scale, dev):
    """Multi-sample mixture: defensive per-bin technique (n_def [n_recv, 64] rays uniform in bin b) + relation techniques
    tech = dict(ri [T] receiver row, z0, z1, p0, pw [T] footprint rectangle, n [T] ray counts, tid [T] identity).
    Every ray's weight = z / (sum_b n_def[b] [w in b] / dOmega + sum_t n_t [w in R_t] / Omega_t) * weight_scale (balance
    heuristic; unbiased for the hemisphere integral of cos * L). Returns numpy dict like stratified_rays (+ 'tech' index,
    -1 for defensive)."""
    nr = len(receivers)
    # defensive rays: R3-type cells inside each bin
    d = stratified_rays(n_def, receivers, seed, pass_id)
    d_tech = np.full(len(d["pid"]), -1, np.int64)
    # relation rays
    tri = np.repeat(np.arange(len(tech["n"])), tech["n"])
    tj = np.concatenate([np.arange(k) for k in tech["n"]]) if len(tri) else np.zeros(0, np.int64)
    ri = tech["ri"][tri]
    pid_t = np.asarray(receivers)[ri]
    tid = tech["tid"][tri]
    ua = hash_u01(seed, pid_t, pass_id + 1000, tid, tj, 2)
    ub = hash_u01(seed, pid_t, pass_id + 1000, tid, tj, 3)
    # spatial: equal-area cells over the technique's n_t rays, permuted
    # spatial cell of ray tj = rank of its hashed key inside its technique (vectorised; same rule as stratified_rays)
    su0 = np.empty(len(tri), np.float64); su1 = np.empty(len(tri), np.float64)
    s_key = hash_u01(seed, pid_t, pass_id + 1000, tid, tj, 99)
    s_u0 = hash_u01(seed, pid_t, pass_id + 1000, tid, tj, 0); s_u1 = hash_u01(seed, pid_t, pass_id + 1000, tid, tj, 1)
    if len(tri):
        order = np.lexsort((tj, s_key, tri))
        starts = np.r_[0, np.flatnonzero(np.diff(tri[order])) + 1]
        sidx = np.empty(len(tri), np.int64)
        sidx[order] = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        ntr = tech["n"][tri]
        for nv in np.unique(ntr):
            m = ntr == nv
            x0, x1, y0, y1 = cells_cached(int(nv))
            sc = sidx[m]
            su0[m] = x0[sc] + (x1[sc] - x0[sc]) * s_u0[m]
            su1[m] = y0[sc] + (y1[sc] - y0[sc]) * s_u1[m]
    z = tech["z0"][tri] + (tech["z1"][tri] - tech["z0"][tri]) * ua.astype(np.float64)
    phi = tech["p0"][tri] + tech["pw"][tri] * ub.astype(np.float64)
    phi = np.remainder(phi + math.pi, TWO_PI) - math.pi
    iz = np.clip(np.floor(z * NZ), 0, NZ - 1).astype(np.int64)
    ip = np.clip(np.floor((phi + math.pi) * NPHI / TWO_PI), 0, NPHI - 1).astype(np.int64)
    clip = lambda x: np.clip(x, 0.0, np.float32(0.99999994)).astype(np.float32)
    rb = iz * NPHI + ip
    ru2 = clip(z * NZ - iz); ru3 = clip((phi + math.pi) * NPHI / TWO_PI - ip)
    out = dict(pid=np.concatenate([d["pid"], pid_t]), b=np.concatenate([d["b"], rb]),
               u0=np.concatenate([d["u0"], clip(su0)]), u1=np.concatenate([d["u1"], clip(su1)]),
               u2=np.concatenate([d["u2"], ru2]), u3=np.concatenate([d["u3"], ru3]),
               tech=np.concatenate([d_tech, tri]))
    # the direction actually traced is dir_in_bin(b, u2, u3): recompute z, phi from the float32 offsets
    zz = ((out["b"] // NPHI) + out["u2"].astype(np.float64)) / NZ
    ph = ((out["b"] % NPHI) + out["u3"].astype(np.float64)) * TWO_PI / NPHI - math.pi
    row = np.concatenate([_rows(receivers, d["pid"]), ri])
    # balance-heuristic denominator
    dens = n_def[row, out["b"]] / DOMEGA
    if len(tri):
        dens = dens + _tech_density(row, zz, ph, tech, nr, dev)
    out["z"] = zz
    out["w"] = zz / dens * weight_scale
    out["ident"] = np.concatenate([d["ident"], np.stack([pid_t, np.full_like(pid_t, pass_id + 1000), tid, tj], 1)])
    return out


def _rows(receivers, pid):
    """Row of every pid in the receiver list (vectorised lookup table)."""
    receivers = np.asarray(receivers, np.int64); pid = np.asarray(pid, np.int64)
    if not len(pid):
        return np.zeros(0, np.int64)
    lut = np.full(max(int(receivers.max()), int(pid.max())) + 1, -1, np.int64)
    lut[receivers] = np.arange(len(receivers))
    r = lut[pid]
    assert np.all(r >= 0), "ray of a receiver outside the list"
    return r


def _tech_density(row, z, ph, tech, nr, dev, chunk=1 << 22):
    """sum over the ray's receiver's techniques of n_t [w in R_t] / Omega_t (GPU, segment-wise)."""
    tr = torch.as_tensor(tech["ri"], device=dev)
    order = torch.argsort(tr, stable=True)
    tr = tr[order]
    cnt = torch.bincount(tr, minlength=nr)
    start = torch.zeros(nr + 1, device=dev, dtype=torch.long); start[1:] = torch.cumsum(cnt, 0)
    g = lambda k: torch.as_tensor(np.asarray(tech[k], np.float64), device=dev)[order]
    z0, z1, p0, pw = g("z0"), g("z1"), g("p0"), g("pw")
    nt = torch.as_tensor(np.asarray(tech["n"], np.float64), device=dev)[order]
    om = ((z1 - z0) * pw).clamp_min(1e-300)
    rowt = torch.as_tensor(row, device=dev)
    zt = torch.as_tensor(z, device=dev); pt = torch.as_tensor(ph, device=dev)
    out = torch.zeros(len(row), device=dev, dtype=torch.float64)
    maxc = int(cnt.max()) if nr else 0
    for j in range(maxc):
        has = cnt[rowt] > j
        if not bool(has.any()):
            break
        idx = (start[rowt] + j).clamp(max=len(tr) - 1)
        inz = (zt >= z0[idx]) & (zt <= z1[idx])
        dphi = torch.remainder(pt - p0[idx], TWO_PI)
        inp = (dphi <= pw[idx]) | (pw[idx] >= TWO_PI)
        out = out + torch.where(has & inz & inp, nt[idx] / om[idx], torch.zeros_like(out))
    return out.cpu().numpy()


# --------------------------------------------------------------------------------------------------------- completeness
def covered(H, recs, fp, pid, hit, z, phi, dev):
    """For rays (receiver pid, hit patch, direction z / phi in the receiver frame) with hit >= 0: is there a record of pid whose
    node subtree contains the hit patch AND whose footprint contains the direction? Returns bool per ray."""
    lpos, nlo, nhi = H.leaf_ranges()
    rr = recs["recv"].cpu().numpy(); nd = recs["node"].cpu().numpy()
    order = np.argsort(rr, kind="stable")
    rr, nd = rr[order], nd[order]
    fz0, fz1, fp0, fpw, emp = (fp[k].cpu().numpy()[order] for k in ("z0", "z1", "p0", "pw", "empty"))
    starts = np.searchsorted(rr, pid, "left"); ends = np.searchsorted(rr, pid, "right")
    T = lambda x, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=dt)
    st, en = T(starts, torch.long), T(ends, torch.long)
    hp = T(lpos[np.maximum(hit, 0)], torch.long)
    lo_, hi_ = T(nlo[nd], torch.long), T(nhi[nd], torch.long)
    z0, z1, p0, pw, em = T(fz0), T(fz1), T(fp0), T(fpw), T(emp, torch.bool)
    zt, pt = T(z), T(phi)
    ok = torch.zeros(len(pid), device=dev, dtype=torch.bool)
    sub = torch.zeros(len(pid), device=dev, dtype=torch.bool)
    maxc = int((ends - starts).max()) if len(pid) else 0
    for j in range(maxc):
        idx = st + j
        has = idx < en
        idx = idx.clamp(max=len(z0) - 1)
        insub = has & (hp >= lo_[idx]) & (hp <= hi_[idx])
        inz = (zt >= z0[idx] - 1e-9) & (zt <= z1[idx] + 1e-9)
        inp = (torch.remainder(pt - p0[idx], TWO_PI) <= pw[idx] + 1e-9) | (pw[idx] >= TWO_PI)
        sub |= insub
        ok |= insub & inz & inp & ~em[idx]
    return ok.cpu().numpy() | (hit < 0), sub.cpu().numpy() | (hit < 0)


# --------------------------------------------------------------------------------------------------------- R4 (shared)
def techniques(H, R, recs, fp, p1, tr1, tmax, budget2):
    """R4 relation-local technique selection (same rule as eval126_131.r4_techniques; vectorised per receiver)."""
    ri = recs["ri"].cpu().numpy(); node = recs["node"].cpu().numpy()
    z0, z1, p0, pw = (fp[k].cpu().numpy() for k in ("z0", "z1", "p0", "pw"))
    om, empty = fp["omega"].cpu().numpy(), fp["empty"].cpu().numpy()
    dist, rad = fp["dist"].cpu().numpy(), fp["rad"].cpu().numpy()
    kleaf = recs["kleaf"]
    small = (~empty) & (om < DOMEGA) & (om > 0)
    lpos, nlo, nhi = H.leaf_ranges()
    prow = _rows(R, p1["pid"])                    # receiver row of every pass-1 ray (R need not be sorted)
    rord = np.argsort(prow, kind="stable")
    hz = ((p1["b"] // NPHI) + p1["u2"].astype(np.float64)) / NZ
    hph = ((p1["b"] % NPHI) + p1["u3"].astype(np.float64)) * TWO_PI / NPHI - math.pi
    hpos = np.where(tr1["hit"] >= 0, lpos[np.maximum(tr1["hit"], 0)], -1)
    tt = tr1["t"]
    ray_start = np.searchsorted(prow[rord], np.arange(len(R) + 1))
    tech = dict(ri=[], z0=[], z1=[], p0=[], pw=[], n=[], tid=[], state=[])
    stats = dict(candidates=0, observed=0, refuted=0, unobserved=0)
    rord_r = np.argsort(ri, kind="stable")
    rec_start = np.searchsorted(ri[rord_r], np.arange(len(R) + 1))
    for i in range(len(R)):
        sel = rord_r[rec_start[i]:rec_start[i + 1]]
        sel = sel[small[sel]]
        if not len(sel):
            continue
        rays = rord[ray_start[i]:ray_start[i + 1]]
        hp_, hz_, hph_, tt_ = hpos[rays], hz[rays], hph[rays], tt[rays]
        nd = node[sel]
        obs = ((hp_[None, :] >= nlo[nd][:, None]) & (hp_[None, :] <= nhi[nd][:, None])).any(1)
        inz = (hz_[None, :] >= z0[sel][:, None]) & (hz_[None, :] <= z1[sel][:, None])
        inp = (np.remainder(hph_[None, :] - p0[sel][:, None], TWO_PI) <= pw[sel][:, None]) | (pw[sel][:, None] >= TWO_PI)
        inside = inz & inp
        near = (dist[sel] - rad[sel])[:, None]
        allnear = np.where(inside, tt_[None, :] < near, True).all(1)
        refuted = (~obs) & (inside.sum(1) >= 2) & allnear
        state = np.where(obs, 1, np.where(refuted, 2, 0))
        a = kleaf[sel] * np.where(obs, 1.0, np.where(refuted, 0.25, 2.0))
        stats["candidates"] += len(sel); stats["observed"] += int(obs.sum()); stats["refuted"] += int(refuted.sum())
        stats["unobserved"] += int((state == 0).sum())
        top = np.lexsort((node[sel], -a))[:tmax]        # ties by canonical node id
        nt = apportion(budget2, a[top][None, :], floor=0)[0]
        keep = nt > 0
        tech["ri"].append(np.full(int(keep.sum()), i)); tech["z0"].append(z0[sel[top]][keep]); tech["z1"].append(z1[sel[top]][keep])
        tech["p0"].append(p0[sel[top]][keep]); tech["pw"].append(pw[sel[top]][keep]); tech["n"].append(nt[keep])
        tech["tid"].append(node[sel[top]][keep]); tech["state"].append(state[top][keep])
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in tech.items()}
    for k in ("ri", "n", "tid", "state"):
        out[k] = out[k].astype(np.int64)
    return out, stats


def r4_pass2(R, recs, fp, H, c, p1, tr1, seed, budget, tmax, dev):
    """Pass 2 of R4 for receivers R given their pass-1 rays / trace (identity, distance) and key densities c [len(R), 64]:
    defensive part max(budget/4, 64) rays by the R3 rule + relation-local techniques on the rest. Returns p2, tech, n_def,
    stats. Per receiver it depends only on that receiver's records, footprints, c and pass-1 rays (subset independent)."""
    half = budget // 2
    nd = max(half // 2, NB)                       # the defensive part covers every bin (>= 1 ray per bin)
    q = half - nd
    n_def = apportion(nd, c)
    tech, stats = techniques(H, R, recs, fp, p1, tr1, tmax, q)
    used = np.bincount(tech["ri"], weights=tech["n"], minlength=len(R)).astype(np.int64) if len(tech["n"]) else np.zeros(len(R), np.int64)
    short = np.flatnonzero(q - used)              # receivers without (enough) techniques give the rest to the defensive part
    if len(short):
        for k in np.unique(used[short]):
            rows = short[used[short] == k]
            n_def[rows] = apportion(half - int(k), c[rows])
    p2 = mixture_rays(R, tech, n_def, seed, 42, 0.5, dev)
    stats.update(techniques=int(len(tech["n"])), tech_rays=int(tech["n"].sum()) if len(tech["n"]) else 0)
    return p2, tech, n_def, stats


def r4_plan(R, recs, fp, H, seed, budget, tmax, trace, dev):
    """R4 = pass 1 (R3 at budget/2, weight 1/2: the pilot, kept) + pass 2 (budget/2, weight 1/2): a defensive mixture of
    (a) a defensive technique holding max(half of pass 2, 64) rays, allocated by the R3 rule (>= 1 ray per bin), and (b)
    relation-local footprint techniques holding the rest (top tmax records by pilot score). trace(rays) -> dict(hit, t)."""
    c = bin_weights(fp, recs, len(R), dev).cpu().numpy()
    p1 = stratified_rays(apportion(budget // 2, c), R, seed, 41, 0.5)
    tr1 = trace(p1)
    p2, tech, n_def, stats = r4_pass2(R, recs, fp, H, c, p1, tr1, seed, budget, tmax, dev)
    r = {k: np.concatenate([p1[k], p2[k]]) for k in ("pid", "b", "u0", "u1", "u2", "u3", "w", "z")}
    return r, stats, (p1, tr1)


def subset_records(recs, rows, dev):
    """Records of receiver rows `rows` (sorted, indices into recs' receiver list), re-indexed to 0..len(rows)-1. Keeps the
    (receiver, node) order."""
    ri = recs["ri"].cpu().numpy()
    lut = np.full(int(ri.max()) + 1 if len(ri) else 1, -1, np.int64)
    rows = np.asarray(rows, np.int64)
    lut[rows[rows < len(lut)]] = np.arange(len(rows))[rows < len(lut)]
    m = lut[ri] >= 0 if len(ri) else np.zeros(0, bool)
    mt = torch.as_tensor(m, device=dev)
    out = dict(recv=recs["recv"][mt], ri=torch.as_tensor(lut[ri[m]], device=dev), node=recs["node"][mt],
               unresolved=recs["unresolved"][mt])
    if "kleaf" in recs:
        out["kleaf"] = np.asarray(recs["kleaf"])[m]
    return out
