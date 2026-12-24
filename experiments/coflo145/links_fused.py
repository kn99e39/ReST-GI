"""WL145 development probe (not a protocol): the entries stage of links_blocks.py as fused Dr.Jit kernels.

The same relation and the same selective update as ``BlockLinks``; the per-leaf work (bundle test against the
blockers' bounds, segment tests, closed-form term, footprint) runs in three kinds of kernel, one launch each per round,
instead of several hundred tensor operations with full-size temporaries.

    python links_fused.py <out.json> [--start rest] [--to cube_turn]     (also checks itself against BlockLinks)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import drjit as dr                                                              # noqa: E402
from drjit.cuda import Float64 as F, Int32 as I, UInt32 as U                    # noqa: E402

import links_blocks as K                                                        # noqa: E402
from links_blocks import B, L, DT, BlockLinks, Elements, torch                  # noqa: E402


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


class FusedLinks(BlockLinks):

    # ------------------------------------------------------------------------------------------------ data on the Dr.Jit side
    def _import(self):
        t = self.tab
        self.d_centre, self.d_normal, self.d_tangent, self.d_corner = (_f(v.reshape(-1)) for v in (t.centre, t.normal, t.tangent, t.corner))
        self.d_surf, self.d_area = _u(self.surf), _f(self.area)
        self.d_ebase, self.d_cbase = _u(t.ebase), _u(t.cbase)
        self.proj_ring = [float(v) for v in self.car.bin_projected.view(self.car.nz, self.car.nphi)[:, 0]]

    def _pose(self):
        super()._pose()
        self.d_R, self.d_t = _f(self.R.reshape(-1)), _f(self.t.reshape(-1))
        op = lambda v: dr.opaque(F, float(v))
        self.d_inv = [[op(v) for v in inv[:3].reshape(-1)] for inv in self.inv]
        self.d_bound = [([op(v) for v in self.bound_c[b]], op(self.bound_r[b])) for b in range(len(self.blockers))]
        self.d_binv = _f(torch.stack([inv[:3].reshape(-1) for inv in self.inv]).reshape(-1))
        self.d_bkind = _u(torch.tensor([("sphere", "box", "rect").index(kind) for kind, _ in self.blockers], device=self.car.device))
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
        mask = I(0)
        for b, (bc, br) in enumerate(self.d_bound):
            e = sub(bc, x)
            s0 = dot(e, d) / l2
            g2 = dr.maximum(dot(e, e) - s0 * s0 * l2, 0.)
            s = dr.select(room > 1e-12 * l2, s0 + delta * dr.sqrt(g2 / (l2 * dr.maximum(room, 1e-300))), dr.select(delta > 0, F(1.), F(0.)))
            s = dr.clamp(s, 0., 1.)
            near = dr.sqrt(g2 + l2 * (s - s0) * (s - s0)) - rr - s * delta <= br
            mask |= dr.select(near, I(1 << b), I(0))
        return [mask] + x + d + [rr, rs]

    def _k_hits(self, c, leaf, blocker):
        """One lane per (link, blocker, segment): the number of the link's blockers that segment q meets, [n * S]."""
        S, n = self.Wr.shape[0], dr.width(c[0])
        lane = dr.arange(U, dr.width(leaf) * S)
        pair, q = lane // S, lane % S
        lf, b = dr.gather(U, leaf, pair), dr.gather(U, blocker, pair)
        rp, rl, ri, rj, sp, sl, si, sj = (dr.gather(U, v, lf) for v in c)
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
        out = dr.zeros(I, n * S)
        dr.scatter_reduce(dr.ReduceOp.Add, out, dr.select(hit, I(1), I(0)), lf * S + q)
        return out

    def _k_term(self, c, tau, cells):
        """Closed-form term and footprint of leaves; ``cells``: 0 for a planar sender, else the curved cells a side."""
        rp, rl, ri, rj, sp, sl, si, sj = c
        nz, nphi = self.car.nz, self.car.nphi
        er, Rr, tr = self._side(rp, rl, ri, rj)
        es, Rs, ts = self._side(sp, sl, si, sj)
        x, nx, tx = self._vec(self.d_centre, er, Rr, tr), self._vec(self.d_normal, er, Rr), self._vec(self.d_tangent, er, Rr)
        y, ny, ty = self._vec(self.d_centre, es, Rs, ts), self._vec(self.d_normal, es, Rs), self._vec(self.d_tangent, es, Rs)
        bx, by = cross(nx, tx), cross(ny, ty)
        as_ = dr.gather(F, self.d_area, sp) / F(U(1) << (sl + sl))
        if cells == 0:
            q = self._quad(sp, sl, si, sj, Rs, ts)
            exact = polygon(nx, [sub(q[k], x) for k in (0, 1, 3, 2)])
        else:
            lv, shift = sl + int(math.log2(cells)), int(math.log2(cells))
            grid = [[sub(self._corner(sp, lv, (si << shift) + a, (sj << shift) + b, Rs, ts), x) for b in range(cells + 1)] for a in range(cells + 1)]
            cell = as_ / (cells * cells)
            exact = F(0)
            for a in range(cells):
                for b in range(cells):
                    V = [grid[a][b], grid[a + 1][b], grid[a + 1][b + 1], grid[a][b + 1]]
                    nq = cross(sub(V[2], V[0]), sub(V[3], V[1]))
                    area = .5 * dr.sqrt(dot(nq, nq))
                    flip = dr.select(dot(nq, ny) < 0, -1., 1.)
                    mean = [(V[0][k] + V[1][k] + V[2][k] + V[3][k]) * .25 for k in range(3)]
                    facing = dot(mean, nq) * flip < 0
                    exact += dr.select(facing, polygon(nx, V) * cell / dr.maximum(area, 1e-300), 0.)
        d = sub(y, x)
        r2 = dot(d, d)
        inv = 1 / dr.maximum(dr.sqrt(r2), 1e-30)
        ww = [d[k] * inv for k in range(3)]
        cy = -dot(ww, ny)
        omega = dr.maximum(cy, .05) * as_ / (r2 + as_ / math.pi)
        G = dr.select(exact > 1e-12, exact * tau / F(U(1) << (rl + rl)), 0.)
        # sender bin (carrier.direction_coords of the direction away from the sender)
        zs = dr.clamp(cy, 0., 1.)
        ps = (dr.atan2(-dot(ww, by), -dot(ww, ty)) + math.pi) / (2 * math.pi)
        bo = I(dr.clamp(dr.floor(zs * nz), 0, nz - 1)) * nphi + I(dr.clamp(dr.floor(ps * nphi), 0, nphi - 1))
        # footprint: a box of the element's solid angle around its direction in the (cos, azimuth) plane
        z = dr.clamp(dot(ww, nx), 0., 1.)
        phf = (dr.atan2(dot(ww, bx), dot(ww, tx)) + math.pi) / (2 * math.pi)
        sin = dr.maximum(dr.sqrt(dr.maximum(1 - z * z, 0.)), .05)
        ap = dr.minimum(dr.sqrt(omega) / 2 / sin / (2 * math.pi), .5 / nphi)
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
        kk = dr.clamp(dr.floor(phf * nphi), 0, nphi - 1)
        e0 = [(kk + o) / nphi for o in (-1., 0., 1.)]
        plo = [dr.maximum(phf - ap, e) for e in e0]
        phi = [dr.minimum(phf + ap, e + 1 / nphi) for e in e0]
        fp = [dr.maximum(phi[o] - plo[o], 0.) for o in range(3)]
        none = (fp[0] + fp[1] + fp[2]) <= 0
        fp = [dr.select(none, 1. if o == 1 else 0., fp[o]) for o in range(3)]
        tp = fp[0] + fp[1] + fp[2]
        fp = [v / tp for v in fp]
        ppc = [dr.clamp(((plo[o] + phi[o]) / 2 - e0[o]) * nphi, 0., 1.) for o in range(3)]
        kb = [I(kk + o) for o in (-1., 0., 1.)]
        kb = [dr.select(v < 0, v + nphi, dr.select(v >= nphi, v - nphi, v)) for v in kb]
        coef = []
        for r in range(nz):
            for o in range(3):
                f = fz[r] * fp[o]
                coef.append(dr.select(f > 1e-6, G * f / self.proj_ring[r], 0.))
        return coef + zzc + ppc + kb + [bo]

    # ------------------------------------------------------------------------------------------------ entries
    def _run(self, kernel, c, *args):
        out = kernel([_u(v) for v in c], *args)
        dr.eval(*out) if isinstance(out, list) else dr.eval(out)
        return [o.torch() for o in out] if isinstance(out, list) else out.torch()

    def _evaluate(self, leaf, owner):
        """As BlockLinks._evaluate; the rounds only classify (bundle and segment tests), the closed-form terms of all
        final leaves are computed once at the end."""
        if not hasattr(self, "d_centre"):
            self._import()
        out = dict(row=[], col=[], coef=[], wx=[], wy=[], wa=[], owner=[], key=[])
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
                     owner=torch.long, key=torch.long)
        return {k: (torch.cat(v) if v else torch.zeros((0, 4) if k in ("wx", "wy", "wa") else (0,), dtype=empty[k], device=dev))
                for k, v in out.items()}

    def _classify(self, c, own, first):
        rp, rl, ri, rj, sp, sl, si, sj = c
        n, dev = c.shape[1], c.device
        S = self.Wr.shape[0]
        res = self._run(self._k_bundle, c)
        bits = res[0].long()
        near = ((bits[:, None] >> torch.arange(len(self.blockers), device=dev)[None]) & 1).bool()
        if first:
            self.near[own] = near
            self.cache[own] = torch.stack(res[1:], 1)
        d = torch.stack(res[4:7], 1)
        ar, as_ = self.area[rp] / 4 ** rl.to(DT), self.area[sp] / 4 ** sl.to(DT)
        r2 = (d * d).sum(-1)
        near = near & (self.surf[rp][:, None] != self.block_surface[None]) & (self.surf[sp][:, None] != self.block_surface[None])
        tau = torch.ones(n, dtype=DT, device=dev)
        pl, pb = torch.nonzero(near, as_tuple=True)
        if len(pl):
            m = torch.unique(pl)                                        # the links that have a blocker to test
            local = torch.zeros(n, dtype=torch.long, device=dev)
            local[m] = torch.arange(len(m), device=dev)
            hits = self._run(self._k_hits, c[:, m], _u(local[pl]), _u(pb)).view(len(m), S)
            tau[m] = 1 - (hits > 0).to(DT).mean(1)
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        part = (tau > 0) & (tau < 1)
        can_s, can_r = sl < self.vis_level, rl < self.vis_level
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
        cells = torch.where(self.planar[sp], torch.zeros_like(sl), torch.ones_like(sl) << (self.curve - sl).clamp_min(0))
        nz, nphi, NB = self.car.nz, self.car.nphi, self.NB
        pair = lambda v: torch.stack((1 - v, v), -1)
        groups = [k for m in torch.unique(cells).tolist() for k in torch.nonzero(cells == m)[:, 0].split(self.chunk)]
        for k in groups:                                                # one kind of sender per launch, bounded memory
            m = int(cells[k[0]])
            res = self._run(self._k_term, c[:, k], _f(tau[k]), int(m))
            coef = torch.stack(res[:nz * 3], 1).view(len(k), nz, 3)
            zzc, ppc = torch.stack(res[nz * 3:nz * 4], 1), torch.stack(res[nz * 4:nz * 4 + 3], 1)
            kb, bo = torch.stack(res[nz * 4 + 3:nz * 4 + 6], 1).long(), res[nz * 4 + 6].long()
            ia, ir, io = torch.nonzero(coef > 0, as_tuple=True)
            g = k[ia]
            be = ir * nphi + kb[ia, io]
            ux, vx = (ri[g].to(DT) + .5) * .5 ** rl[g].to(DT), (rj[g].to(DT) + .5) * .5 ** rl[g].to(DT)
            uy, vy = (si[g].to(DT) + .5) * .5 ** sl[g].to(DT), (sj[g].to(DT) + .5) * .5 ** sl[g].to(DT)
            out["row"].append(rp[g] * NB + be)
            out["col"].append(sp[g] * NB + bo[ia])
            out["coef"].append(coef[ia, ir, io].float())
            out["wx"].append((pair(ux)[:, :, None] * pair(vx)[:, None, :]).reshape(-1, 4).float())
            out["wy"].append((pair(uy)[:, :, None] * pair(vy)[:, None, :]).reshape(-1, 4).float())
            out["wa"].append((pair(zzc[ia, ir])[:, :, None] * pair(ppc[ia, io])[:, None, :]).reshape(-1, 4).float())
            out["owner"].append(own[g])
            if self.keys:
                key = rp[g]
                for v, bits_ in ((rl, 3), (ri, 7), (rj, 7), (sp, 12), (sl, 3), (si, 7), (sj, 7)):
                    key = (key << bits_) | v[g]
                out["key"].append((key << 6) | be)
            del res, coef, zzc, ppc, kb, bo
            if len(groups) > 4:
                dr.flush_malloc_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="rest")
    ap.add_argument("--to", nargs="+", default=["cube_turn"])
    ap.add_argument("--repeat", type=int, default=4)
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    cfg = dict(eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2, keys=True)
    rows = []
    for target in a.to:
        fx = L.fixture("P", a.start)
        car = fx.carrier
        tables = Elements(car, 6)
        plain = BlockLinks(car, tables=tables, **cfg)
        build = lambda: FusedLinks(car, tables=tables, chunk=1 << 22, **cfg)
        full0 = [build() for _ in range(a.repeat)]
        rel = full0[-1]
        # against the tensor version: the same entries, coefficients equal to rounding
        oa, ob = torch.argsort(plain.ent["key"]), torch.argsort(rel.ent["key"])
        same_keys = len(oa) == len(ob) and bool((plain.ent["key"][oa] == rel.ent["key"][ob]).all())
        worst = float(((plain.ent["coef"][oa] - rel.ent["coef"][ob]).abs() / plain.ent["coef"][oa].abs().clamp_min(1e-12)).max()) if same_keys else None
        row = dict(start=a.start, to=target, tensor_full_s=round(plain.seconds, 4), fused_full_s=[round(r.seconds, 4) for r in full0],
                   fused_full_times={k: round(v, 4) for k, v in rel.times.items()}, same_links_as_tensor_version=same_keys,
                   entry_counts=(len(oa), len(ob)), worst_relative_coefficient_difference=worst, **rel.stats)
        del full0, plain
        moved = [n for n in L.POSES[target] if not (L.POSES[target][n] == L.POSES[a.start][n]).all()]
        for n in moved:
            K.move(car, n, L.POSES[a.start][n], L.POSES[target][n])
        counts = rel.update()
        row.update(moved=moved, update_s=round(rel.seconds, 4), update_times={k: round(v, 4) for k, v in rel.times.items()}, **{f"update_{k}": v for k, v in counts.items()})
        full1 = [build() for _ in range(a.repeat)]
        ok, diff = K.same_entries(rel, full1[-1])
        row.update(full_target_s=[round(r.seconds, 4) for r in full1], same_as_full_rebuild=ok, differing=diff)
        times = []
        for _ in range(3):                                                   # warm updates there and back
            for src, dst in ((target, a.start), (a.start, target)):
                for n in moved:
                    K.move(car, n, L.POSES[src][n], L.POSES[dst][n])
                rel.update()
                times.append(round(rel.seconds, 4))
        ok2, _ = K.same_entries(rel, build())           # the poses went there and back: compare at the matrices of now
        row.update(update_warm_s=times, same_after_six_more_updates=ok2)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del rel, full1, tables
        L.release()
    Path(a.out).write_text(json.dumps(dict(rows=rows), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
