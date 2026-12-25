"""The link relation of ``coflo.transport.links`` with the per-leaf work in fused Dr.Jit kernels.

The same relation and the same selective update as ``LinkRelation``; the bundle test against the blockers' bounds, the
segment tests, the closed-form term and the footprint run in kernels, one launch each per round, instead of several
hundred tensor operations with full-size temporaries. The entries equal the tensor version's up to rounding of the
coefficients; an update equals a build from nothing bit for bit.
"""

import math
import time

import drjit as dr
import torch
from drjit.cuda import Float64 as F, Int32 as I, UInt32 as U

from .links import DT, Elements, LinkRelation, ap_max, azimuth_sectors


def _u(x):
    return U(I(x.to(torch.int32).contiguous()))


def _f(x):
    return F(x.to(DT).contiguous())


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def sub(a, b):
    return [a[k] - b[k] for k in range(3)]


def polygon(n, V):
    """links_dev.polygon_projected for one point per lane: n and the four vertices V (cyclic) as component lists."""
    tol = 1e-9
    h = [dot(v, n) for v in V]

    def term(a, b):
        c = cross(a, b)
        s = dr.sqrt(dot(c, c))
        return dot(c, n) * dr.atan2(s, dot(a, b)) / dr.maximum(s, 1e-300)

    total = F(0)
    E, N = [F(0)] * 3, [F(0)] * 3
    leaves, enters = False, False
    for k in range(4):
        a, b, ha, hb = V[k], V[(k + 1) % 4], h[k], h[(k + 1) % 4]
        up, upn = ha > -tol, hb > -tol
        den = ha - hb
        t = dr.clamp(ha / dr.select(dr.abs(den) < 1e-300, 1., den), 0., 1.)
        X = [a[q] + t * (b[q] - a[q]) for q in range(3)]
        A = [dr.select(up, a[q], X[q]) for q in range(3)]
        Bq = [dr.select(upn, b[q], X[q]) for q in range(3)]
        total += dr.select(up | upn, term(A, Bq), 0.)
        leave, enter = up & ~upn, ~up & upn
        E = [E[q] + dr.select(leave, X[q], 0.) for q in range(3)]
        N = [N[q] + dr.select(enter, X[q], 0.) for q in range(3)]
        leaves, enters = leaves | leave, enters | enter
    total += dr.select(leaves & enters, term(E, N), 0.)
    return dr.abs(total) / 2


class KernelLinkRelation(LinkRelation):

    # ------------------------------------------------------------------------------------------------ data on the Dr.Jit side
    def _import(self):
        t = self.tab
        self.d_centre, self.d_normal, self.d_tangent, self.d_corner = (_f(v.reshape(-1)) for v in (t.centre, t.normal, t.tangent, t.corner))
        self.d_surf, self.d_area, self.d_share = _u(self.surf), _f(self.area), _f(t.share)
        self.d_ebase, self.d_cbase = _u(t.ebase), _u(t.cbase)
        self.proj_ring = [float(v) for v in self.car.bin_projected.view(self.car.nz, self.car.nphi)[:, 0]]
        self.proj_host = self.car.bin_projected.view(self.car.nz, self.car.nphi)[:, 0].to(DT)
        self.d_planar = _u(self.planar)
        # the four hat weights of an element's centre on its patch, by (level, i, j)
        pair = lambda v: torch.stack((1 - v, v), -1)
        hats, self.hat_base = [], []
        for l in range(t.L + 1):
            g = (torch.arange(1 << l, dtype=DT, device=self.car.device) + .5) * .5 ** l
            self.hat_base.append(sum(4 ** k for k in range(l)))
            hats.append((pair(g)[:, None, :, None] * pair(g)[None, :, None, :]).reshape(-1, 4).float())
        self.hat, self.hat_base = torch.cat(hats), torch.tensor(self.hat_base, device=self.car.device)

    def _pose(self):
        super()._pose()
        self.d_R, self.d_t = _f(self.R.reshape(-1)), _f(self.t.reshape(-1))
        op = lambda v: dr.opaque(F, v)
        bound = torch.cat((self.bound_c, self.bound_r[:, None]), 1).cpu().tolist()
        self.d_bound = [([op(v) for v in row[:3]], op(row[3])) for row in bound]
        if self.inv:                                              # a relation without blockers runs no segment test
            self.d_binv = _f(torch.stack(self.inv)[:, :3].reshape(-1))
            self.d_bkind = _u(torch.tensor([("sphere", "box", "rect", "mesh").index(kind) for kind, _ in self.blockers], device=self.car.device))
        self.d_W = _f(torch.cat((self.Wr, self.Ws), 1).reshape(-1))
        self._t = time.perf_counter()

    def _side(self, p, l, i, j):
        """Element (p, l, i, j): table index, rotation and translation of its surface."""
        s = dr.gather(U, self.d_surf, p)
        e = dr.gather(U, self.d_ebase, l) + (p << (l + l)) + (i << l) + j
        R = [dr.gather(F, self.d_R, s * 9 + k) for k in range(9)]
        t = [dr.gather(F, self.d_t, s * 3 + k) for k in range(3)]
        return e, R, t

    @staticmethod
    def _turn(R, v):
        return [R[3 * q] * v[0] + R[3 * q + 1] * v[1] + R[3 * q + 2] * v[2] for q in range(3)]

    def _vec(self, table, e, R, t=None):
        v = self._turn(R, [dr.gather(F, table, e * 3 + k) for k in range(3)])
        return v if t is None else [v[k] + t[k] for k in range(3)]

    def _corner(self, p, l, a, b, R, t):
        n = (U(1) << l) + 1
        return self._vec(self.d_corner, dr.gather(U, self.d_cbase, l) + p * n * n + a * n + b, R, t)

    def _element_area(self, p, e):
        """Area of element e (table index) of patch p."""
        return dr.gather(F, self.d_area, p) * dr.gather(F, self.d_share, e)

    def _quad(self, p, l, i, j, R, t):
        """The four corners of a cell in the order of Elements (00, 01, 10, 11)."""
        return [self._corner(p, l, i + a, j + b, R, t) for a in (0, 1) for b in (0, 1)]

    # ------------------------------------------------------------------------------------------------ kernels
    def _k_bundle(self, c):
        rp, rl, ri, rj, sp, sl, si, sj = c
        er, Rr, tr = self._side(rp, rl, ri, rj)
        es, Rs, ts = self._side(sp, sl, si, sj)
        x, y = self._vec(self.d_centre, er, Rr, tr), self._vec(self.d_centre, es, Rs, ts)
        d = sub(y, x)
        reach = lambda quad, centre: dr.sqrt(dr.maximum(dr.maximum(dot(sub(quad[0], centre), sub(quad[0], centre)), dot(sub(quad[1], centre), sub(quad[1], centre))),
                                                        dr.maximum(dot(sub(quad[2], centre), sub(quad[2], centre)), dot(sub(quad[3], centre), sub(quad[3], centre)))))
        rr, rs = reach(self._quad(rp, rl, ri, rj, Rr, tr), x), reach(self._quad(sp, sl, si, sj, Rs, ts), y)
        l2 = dr.maximum(dot(d, d), 1e-30)
        delta = rs - rr
        room = l2 - delta * delta
        mask = dr.zeros(I, dr.width(rp))
        for b, (bc, br) in enumerate(self.d_bound):
            e = sub(bc, x)
            s0 = dot(e, d) / l2
            g2 = dr.maximum(dot(e, e) - s0 * s0 * l2, 0.)
            s = dr.select(room > 1e-12 * l2, s0 + delta * dr.sqrt(g2 / (l2 * dr.maximum(room, 1e-300))), dr.select(delta > 0, F(1.), F(0.)))
            s = dr.clamp(s, 0., 1.)
            near = dr.sqrt(g2 + l2 * (s - s0) * (s - s0)) - rr - s * delta <= br
            mask |= dr.select(near, I(1 << b), I(0))
        return [mask] + x + d + [rr, rs]

    @staticmethod
    def _table(c):
        """A leaf table [8, n] on the Dr.Jit side: one array, row after row."""
        return _u(c.reshape(-1)), c.shape[1]

    @staticmethod
    def _cols(table, lane=None):
        """The eight columns of some leaves of a table (all of them without ``lane``)."""
        big, n = table
        lane = dr.arange(U, n) if lane is None else lane
        return [dr.gather(U, big, lane + k * n) for k in range(8)]

    def _k_hits(self, table, leaf, blocker):
        """One lane per (link, blocker, segment): the number of the link's blockers that segment q meets, [n * S]."""
        S, n = self.Wr.shape[0], table[1]
        lane = dr.arange(U, dr.width(leaf) * S)
        pair, q = lane // S, lane % S
        lf, b = dr.gather(U, leaf, pair), dr.gather(U, blocker, pair)
        rp, rl, ri, rj, sp, sl, si, sj = self._cols(table, lf)
        _, Rr, tr = self._side(rp, rl, ri, rj)
        _, Rs, ts = self._side(sp, sl, si, sj)
        rc, sc = self._quad(rp, rl, ri, rj, Rr, tr), self._quad(sp, sl, si, sj, Rs, ts)
        w = [dr.gather(F, self.d_W, q * 8 + k) for k in range(8)]
        xs = [w[0] * rc[0][a] + w[1] * rc[1][a] + w[2] * rc[2][a] + w[3] * rc[3][a] for a in range(3)]
        ds = [w[4] * sc[0][a] + w[5] * sc[1][a] + w[6] * sc[2][a] + w[7] * sc[3][a] - xs[a] for a in range(3)]
        m = [dr.gather(F, self.d_binv, b * 12 + k) for k in range(12)]
        kind = dr.gather(U, self.d_bkind, b)
        xo = [m[4 * a] * xs[0] + m[4 * a + 1] * xs[1] + m[4 * a + 2] * xs[2] + m[4 * a + 3] for a in range(3)]
        do = [m[4 * a] * ds[0] + m[4 * a + 1] * ds[1] + m[4 * a + 2] * ds[2] for a in range(3)]
        s = dr.clamp(-dot(xo, do) / dr.maximum(dot(do, do), 1e-30), 0., 1.)
        cl = [xo[a] + s * do[a] for a in range(3)]
        sphere = dot(cl, cl) < 1 - 1e-9
        s = -xo[2] / dr.select(dr.abs(do[2]) < 1e-30, 1e-30, do[2])
        rect = (s > 1e-9) & (s < 1 - 1e-9) & (dr.abs(xo[0] + s * do[0]) <= 1) & (dr.abs(xo[1] + s * do[1]) <= 1)
        near, far = F(-math.inf), F(math.inf)
        for a in range(3):
            safe = dr.select(dr.abs(do[a]) < 1e-30, 1e-30, do[a])
            lo, hi = (-1 - xo[a]) / safe, (1 - xo[a]) / safe
            near, far = dr.maximum(near, dr.minimum(lo, hi)), dr.minimum(far, dr.maximum(lo, hi))
        box = (near < far - 1e-9) & (far > 1e-9) & (near < 1 - 1e-9)
        hit = dr.select(dr.eq(kind, 0), sphere, dr.select(dr.eq(kind, 1), box, rect))
        if self.occluder is not None:
            # a mesh blocker: the segment against the scene. The flat cell of a curved end element is not on the
            # surface, so the part of the segment within the element's reach of that end is left out.
            def reach(quad, planar):
                c = [(quad[0][a] + quad[1][a] + quad[2][a] + quad[3][a]) * .25 for a in range(3)]
                far2 = F(0)
                for v in quad:
                    e = sub(v, c)
                    far2 = dr.maximum(far2, dot(e, e))
                return dr.select(dr.neq(dr.gather(U, self.d_planar, planar), 0), 0., dr.sqrt(far2))

            length = dr.sqrt(dot(ds, ds))
            dn = [ds[a] / dr.maximum(length, 1e-30) for a in range(3)]
            t0 = dr.minimum(reach(rc, rp), .45 * length) + 1e-4
            t1 = length - dr.minimum(reach(sc, sp), .45 * length) - 1e-4
            mesh = dr.eq(kind, 3)
            start = [xs[a] + t0 * dn[a] for a in range(3)]
            seen = self.occluder(start, dn, t1 - t0, mesh & (t1 > t0))
            hit = dr.select(mesh, seen, hit)
        out = dr.zeros(I, n * S)
        dr.scatter_reduce(dr.ReduceOp.Add, out, dr.select(hit, I(1), I(0)), lf * S + q)
        return out

    def _k_poly(self, table, leaf, ca, cb, shift):
        """One lane per (leaf, cell of its sender element): the projected solid angle, at the receiver's centre, of the
        cell's flat quadrilateral. A curved sender's cell counts where it faces the point and is scaled to the area of
        the surface it stands for. ``shift``: log2 of the cells a side of the element (0 for a planar sender)."""
        rp, rl, ri, rj, sp, sl, si, sj = self._cols(table, leaf)
        er, Rr, tr = self._side(rp, rl, ri, rj)
        es, Rs, ts = self._side(sp, sl, si, sj)
        x, nx, ny = self._vec(self.d_centre, er, Rr, tr), self._vec(self.d_normal, er, Rr), self._vec(self.d_normal, es, Rs)
        lv, i0, j0 = sl + shift, (si << shift) + ca, (sj << shift) + cb
        V = [sub(self._corner(sp, lv, i0 + a, j0 + b, Rs, ts), x) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        value = polygon(nx, V)
        nq = cross(sub(V[2], V[0]), sub(V[3], V[1]))
        area = .5 * dr.sqrt(dot(nq, nq))
        flip = dr.select(dot(nq, ny) < 0, -1., 1.)
        mean = [(V[0][k] + V[1][k] + V[2][k] + V[3][k]) * .25 for k in range(3)]
        cell = self._element_area(sp, dr.gather(U, self.d_ebase, lv) + (sp << (lv + lv)) + (i0 << lv) + j0)
        curved = dr.select(dot(mean, nq) * flip < 0, value * cell / dr.maximum(area, 1e-300), 0.)
        return dr.select(dr.neq(dr.gather(U, self.d_planar, sp), 0), value, curved)

    def _k_foot(self, c, tau, exact):
        """Footprint of leaves from their closed-form term ``exact``: coefficients over the receiver's bins, sender bin."""
        rp, rl, ri, rj, sp, sl, si, sj = c
        nz, nphi = self.car.nz, self.car.nphi
        er, Rr, tr = self._side(rp, rl, ri, rj)
        es, Rs, ts = self._side(sp, sl, si, sj)
        x, nx, tx = self._vec(self.d_centre, er, Rr, tr), self._vec(self.d_normal, er, Rr), self._vec(self.d_tangent, er, Rr)
        y, ny, ty = self._vec(self.d_centre, es, Rs, ts), self._vec(self.d_normal, es, Rs), self._vec(self.d_tangent, es, Rs)
        bx, by = cross(nx, tx), cross(ny, ty)
        as_ = self._element_area(sp, es)
        d = sub(y, x)
        r2 = dot(d, d)
        inv = 1 / dr.maximum(dr.sqrt(r2), 1e-30)
        ww = [d[k] * inv for k in range(3)]
        cy = -dot(ww, ny)
        omega = dr.maximum(cy, .05) * as_ / (r2 + as_ / math.pi)
        G = dr.select(exact > 1e-12, exact * tau * dr.gather(F, self.d_share, er), 0.)
        # sender bin (carrier.direction_coords of the direction away from the sender)
        zs = dr.clamp(cy, 0., 1.)
        ps = (dr.atan2(-dot(ww, by), -dot(ww, ty)) + math.pi) / (2 * math.pi)
        bo = I(dr.clamp(dr.floor(zs * nz), 0, nz - 1)) * nphi + I(dr.clamp(dr.floor(ps * nphi), 0, nphi - 1))
        # footprint: a box of the element's solid angle around its direction in the (cos, azimuth) plane
        z = dr.clamp(dot(ww, nx), 0., 1.)
        phf = (dr.atan2(dot(ww, bx), dot(ww, tx)) + math.pi) / (2 * math.pi)
        sin = dr.maximum(dr.sqrt(dr.maximum(1 - z * z, 0.)), .05)
        ap = dr.minimum(dr.sqrt(omega) / 2 / sin / (2 * math.pi), ap_max(nphi))
        az = omega / (4 * ap * 2 * math.pi)
        lo, hi = dr.clamp(z - az, 0., 1.), dr.clamp(z + az, 0., 1.)
        zlo = [dr.maximum(lo, r / nz) for r in range(nz)]
        zhi = [dr.minimum(hi, (r + 1) / nz) for r in range(nz)]
        fz = [dr.maximum(zhi[r] * zhi[r] - zlo[r] * zlo[r], 0.) for r in range(nz)]
        total = sum(fz[1:], fz[0])
        ring = dr.clamp(dr.floor(z * nz), 0, nz - 1)
        fz = [dr.select(total <= 0, dr.select(dr.eq(ring, r), 1., 0.), fz[r]) for r in range(nz)]
        total = sum(fz[1:], fz[0])
        fz = [v / total for v in fz]
        zzc = [dr.clamp(((zhi[r] * zhi[r] + zlo[r] * zlo[r]) / 2 - (r / nz) ** 2) / (((r + 1) / nz) ** 2 - (r / nz) ** 2), 0., 1.) for r in range(nz)]
        # the box's cut into azimuth sectors is done on the host (links.azimuth_sectors): near the normal it has
        # as many sectors as the carrier, elsewhere three
        out = fz + zzc + [G, phf, ap, bo]
        if not self.angles:
            return out
        hz = [dr.maximum((zhi[r] * zhi[r] - zlo[r] * zlo[r]) / (((r + 1) / nz) ** 2 - (r / nz) ** 2) / 2, 0.) for r in range(nz)]
        rs = dr.clamp(dr.floor(zs * nz), 0, nz - 1)                            # the direction inside the sender's bin
        zzs = dr.clamp((zs * zs - (rs / nz) ** 2) / (((rs + 1) / nz) ** 2 - (rs / nz) ** 2), 0., 1.)
        pps = dr.clamp(ps * nphi - dr.clamp(dr.floor(ps * nphi), 0, nphi - 1), 0., 1.)
        return out + hz + [zzs, pps]

    # ------------------------------------------------------------------------------------------------ entries
    def _run(self, kernel, *args):
        out = kernel(*args)
        dr.eval(*out) if isinstance(out, list) else dr.eval(out)
        return [o.torch() for o in out] if isinstance(out, list) else out.torch()

    def _evaluate(self, leaf, owner):
        """As LinkRelation._evaluate; the rounds only classify (bundle and segment tests), the closed-form terms of all
        final leaves are computed once at the end."""
        if not hasattr(self, "d_centre"):
            self._import()
        out = dict(row=[], col=[], coef=[], wx=[], wy=[], wa=[], owner=[], key=[], cell=[])
        if self.angles:
            out["ang"] = []
        final, first = [], True
        while leaf.shape[1]:
            kids, kown = [], []
            for c0 in range(0, leaf.shape[1], self.chunk):
                c, o = leaf[:, c0:c0 + self.chunk], owner[c0:c0 + self.chunk]
                done, tau, k, ko = self._classify(c, o, first)
                final.append((c[:, done], o[done], tau[done]))
                if k is not None:
                    kids.append(k)
                    kown.append(ko)
            first = False
            if not kids:
                break
            leaf, owner = self._refine(torch.cat(kids, 1), torch.cat(kown))
        if final:
            self._terms(torch.cat([f[0] for f in final], 1), torch.cat([f[1] for f in final]), torch.cat([f[2] for f in final]), out)
        dr.flush_malloc_cache()                                         # hand the kernels' memory back (shared with torch)
        dev = self.car.device
        empty = dict(row=torch.long, col=torch.long, coef=torch.float32, wx=torch.float32, wy=torch.float32, wa=torch.float32,
                     owner=torch.long, key=torch.long, cell=torch.int32, ang=torch.float32)
        width = dict(wx=4, wy=4, wa=4, ang=7)
        return {k: (torch.cat(v) if v else torch.zeros((0, width[k]) if k in width else (0,), dtype=empty[k], device=dev))
                for k, v in out.items()}

    def _classify(self, c, own, first):
        rp, rl, ri, rj, sp, sl, si, sj = c
        n, dev = c.shape[1], c.device
        S = self.Wr.shape[0]
        table = self._table(c)
        res = self._run(self._k_bundle, self._cols(table))
        bits = res[0].long()
        near = ((bits[:, None] >> torch.arange(len(self.blockers), device=dev)[None]) & 1).bool()
        if first:
            self.near[own] = near
            self.cache[own] = torch.stack(res[1:], 1)
        d = torch.stack(res[4:7], 1)
        ar, as_ = self._area(rp, rl, ri, rj), self._area(sp, sl, si, sj)
        r2 = (d * d).sum(-1)
        # a blocker does not hide a link that starts or ends on it (sphere, box: convex; rectangle: flat), a mesh can
        near = near & (((self.surf[rp][:, None] != self.block_surface[None]) & (self.surf[sp][:, None] != self.block_surface[None]))
                       | self.mesh_blocker[None])
        meshes = torch.nonzero(self.mesh_blocker)[:, 0]
        if len(meshes) > 1:                                      # the scene test covers every mesh: once per link
            any_mesh = near[:, meshes].any(1)
            near[:, meshes] = False
            near[:, meshes[0]] = any_mesh
        tau = torch.ones(n, dtype=DT, device=dev)
        pl, pb = torch.nonzero(near, as_tuple=True)
        blocked = self._covered(c)                               # segments that start or end on a covered point
        if len(pl):
            hits = self._run(self._k_hits, table, _u(pl), _u(pb)).view(n, S) > 0
            blocked = hits if blocked is None else blocked | hits
        if blocked is not None:
            tau = 1 - blocked.to(DT).mean(1)
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        part = (tau > 0) & (tau < 1)
        deep_s, deep_r = self._vis_levels(c)
        can_s, can_r = sl < deep_s, rl < deep_r
        vs = part & can_s & ((oh_s >= oh_r) | ~can_r)
        vr = part & can_r & ~vs
        kids, kown = [], []
        for mask, receiver in ((vs, False), (vr, True)):
            a, b = self._children(c, mask, receiver, own)
            if a is not None:
                kids.append(a)
                kown.append(b)
        return ~(vs | vr) & (tau > 0), tau, (torch.cat(kids, 1) if kids else None), (torch.cat(kown) if kids else None)

    def _terms(self, c, own, tau, out):
        rp, rl, ri, rj, sp, sl, si, sj = c
        n, dev = c.shape[1], c.device
        nz, nphi, NB = self.car.nz, self.car.nphi, self.NB
        # closed-form terms: one lane per cell of the sender element, summed per leaf in a fixed order
        shift = torch.where(self.planar[sp], torch.zeros_like(sl), (self.curve - sl).clamp_min(0))
        cells = 1 << (shift + shift)
        order = torch.argsort(shift, stable=True)                       # leaves with equally many cells together
        first = torch.cumsum(cells[order], 0)
        lanes = int(first[-1]) if n else 0
        first = first - cells[order]
        lane_leaf = torch.repeat_interleave(order, cells[order])
        within = torch.arange(lanes, device=dev) - torch.repeat_interleave(first, cells[order])
        sh = shift[lane_leaf]
        table = self._table(c)
        vals = []
        for k0 in range(0, lanes, self.chunk):
            sl_ = slice(k0, k0 + self.chunk)
            res = self._k_poly(table, _u(lane_leaf[sl_]), _u(within[sl_] >> sh[sl_]), _u(within[sl_] & ((1 << sh[sl_]) - 1)), _u(sh[sl_]))
            dr.eval(res)
            vals.append(res.torch())
        vals = torch.cat(vals) if len(vals) > 1 else vals[0]
        exact = torch.zeros(n, dtype=DT, device=dev)
        count = torch.bincount(shift, minlength=1)
        at, lane0 = 0, 0
        for sh_, cnt in enumerate(count.tolist()):                      # a fixed order of additions per leaf
            if cnt:
                m = 1 << (2 * sh_)
                v = vals[lane0:lane0 + cnt * m].view(cnt, m)
                acc = v[:, 0]
                for q in range(1, m):
                    acc = acc + v[:, q]
                exact[order[at:at + cnt]] = acc
                at, lane0 = at + cnt, lane0 + cnt * m
        for k0 in range(0, n, self.chunk):                              # footprints, bounded memory
            sl_ = slice(k0, k0 + self.chunk)
            lane = None if (k0 == 0 and n <= self.chunk) else dr.arange(U, min(self.chunk, n - k0)) + k0
            res = self._run(self._k_foot, self._cols(table, lane), _f(tau[sl_]), _f(exact[sl_]))
            fz, zzc = torch.stack(res[:nz], 1), torch.stack(res[nz:2 * nz], 1)
            G, phf, ap, bo = res[2 * nz], res[2 * nz + 1], res[2 * nz + 2], res[2 * nz + 3].long()
            la, kb, fp, ppc, hp = azimuth_sectors(phf, ap, nphi)                # rows: (leaf, sector)
            f = fz[la] * fp[:, None]
            ie, ir = torch.nonzero((f > 1e-6) & (G[la] > 0)[:, None], as_tuple=True)
            ia = la[ie]
            g = ia + k0
            be = ir * nphi + kb[ie]
            rpg, rlg, rig, rjg, spg, slg, sig, sjg = c[:, g]
            pair = lambda v: torch.stack((1 - v, v), -1)
            out["row"].append(rpg * NB + be)
            out["col"].append(spg * NB + bo[ia])
            out["coef"].append((G[ia] * f[ie, ir] / self.proj_host[ir]).float())
            out["wx"].append(self.hat[self.hat_base[rlg] + (rig << rlg) + rjg])
            out["wy"].append(self.hat[self.hat_base[slg] + (sig << slg) + sjg])
            out["wa"].append((pair(zzc[ia, ir])[:, :, None] * pair(ppc[ie])[:, None, :]).reshape(-1, 4).float())
            if self.angles:
                hz = torch.stack(res[2 * nz + 4:3 * nz + 4], 1)
                out["ang"].append(torch.stack((zzc[ia, ir], hz[ia, ir], ppc[ie], hp[ie], res[3 * nz + 4][ia], res[3 * nz + 5][ia], slg.to(DT)), -1).float())
            out["owner"].append(own[g])
            out["cell"].append(((rlg << 16) | (rig << 8) | rjg).to(torch.int32))
            if self.keys:
                key = rpg
                for v, bits_ in ((rlg, 3), (rig, 7), (rjg, 7), (spg, 12), (slg, 3), (sig, 7), (sjg, 7)):
                    key = (key << bits_) | v
                out["key"].append((key << 6) | be)
            del res, fz, zzc, G, phf, ap, bo, f
