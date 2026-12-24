"""WL145 development probe (not a protocol): a ray-free link relation with hierarchical refinement, against a traced
reference relation at the resolution the generator reads and writes.

A link joins a receiver element and a sender element (cells of the two patches' charts). A candidate link is split
until both elements subtend at most ``eps`` of a direction bin's solid angle as seen from the other one, and further
(up to ``vis_level``) while its segments are partly blocked. The leaf carries the closed-form term
G = cos_x cos_y A_y / (r^2 + A_y / pi), shared among the receiver's direction bins by the sender element's footprint, and
the visible share of its segments (closed-form tests against the sphere, the box and the light, each in its own
frame). No ray is traced between objects.

    python links_dev.py <out.json> [--poses rest both ...] [--reference 256] [--variants eps,max,vis,r0 ...]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, CouplingRecords, PersistentGenerator, Relation, SenderEndpoints, torch    # noqa: E402

DT = torch.float64
REC = HERE.parents[1] / "results/coflo145/records/test"


class Fixed(PersistentGenerator):
    """The generator's equations with fixed Lambert factors (physical control)."""

    def __init__(self):
        super().__init__(rounds=4, K=1)
        self.log_scale.data.fill_(math.log(math.pi / 16))

    def factors(self, geo):
        n = geo.P * geo.NB
        rho = self.rho[:, None].expand(-1, geo.NB, -1).reshape(n, 3, 1, 1)
        c = torch.zeros(n, 3, 1, 5, device="cuda")
        c[..., 0] = rho[..., 0] / math.pi
        return dict(c=c, d=torch.ones(n, 3, 1, 4, device="cuda"), r=rho.expand(-1, -1, 1, 4) / 4,
                    a=torch.eye(16, device="cuda").expand(n, 3, 16, 16))


def occluders(car):
    """(kind, surface index, world-to-object matrix) of the analytic objects."""
    return [(s.kind, i, car._matrices[i][1]) for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]


def object_hit(kind, inv, x, d):
    """Whether the segment x + s d, 0 <= s <= 1, meets the object (unit sphere or [-1, 1]^3 box in its own frame)."""
    xo = x @ inv[:3, :3].T + inv[:3, 3]
    do = d @ inv[:3, :3].T
    if kind == "sphere":
        s = (-(xo * do).sum(-1) / (do * do).sum(-1).clamp_min(1e-30)).clamp(0, 1)
        c = xo + s[..., None] * do
        return (c * c).sum(-1) < 1 - 1e-9
    safe = torch.where(do.abs() < 1e-30, torch.full_like(do, 1e-30), do)
    a, b = (-1 - xo) / safe, (1 - xo) / safe
    near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
    return (near < far - 1e-9) & (far > 1e-9) & (near < 1 - 1e-9)


def light_hit(x, d, z=2.38, half=.3):
    s = (z - x[..., 2]) / torch.where(d[..., 2].abs() < 1e-30, torch.full_like(d[..., 2], 1e-30), d[..., 2])
    p = x + s[..., None] * d
    return (s > 1e-9) & (s < 1 - 1e-9) & (p[..., 0].abs() <= half) & (p[..., 1].abs() <= half)


def polygon_projected(n, V):
    """Projected solid angle, at a point with normal n [N, 3], of planar quadrilaterals with vertices V [N, 4, 3] given
    relative to the point (any winding): Lambert's contour formula, clipped to the point's hemisphere."""
    tol = 1e-9
    Vn = torch.roll(V, -1, 1)
    h, hn = (V * n[:, None]).sum(-1), (Vn * n[:, None]).sum(-1)
    up, upn = h > -tol, hn > -tol
    t = (h / torch.where((h - hn).abs() < 1e-300, torch.ones_like(h), h - hn)).clamp(0, 1)
    X = V + t[..., None] * (Vn - V)                                              # where an edge crosses the horizon
    A, Bq = torch.where(up[..., None], V, X), torch.where(upn[..., None], Vn, X)

    def term(a, b):
        c = torch.linalg.cross(a, b)
        s = torch.linalg.norm(c, dim=-1)
        return (c * n.view(-1, *([1] * (a.dim() - 2)), 3)).sum(-1) * torch.atan2(s, (a * b).sum(-1)) / s.clamp_min(1e-300)

    total = (term(A, Bq) * (up | upn)).sum(1)
    leave, enter = up & ~upn, ~up & upn                                         # a convex polygon has at most one of each
    E = (X * leave[..., None]).sum(1)
    N = (X * enter[..., None]).sum(1)
    crossing = leave.any(1) & enter.any(1)
    total = total + torch.where(crossing, term(E, N), torch.zeros_like(total))
    return total.abs() / 2


class HLinks:
    """The relation of one geometry from hierarchically refined links; gather / gather_full as Relation."""

    def __init__(self, car, eps=.5, max_level=5, vis_level=3, r0=1, footprint=True, chunk=1 << 20, kernel="polygon",
                 eps_r=None, max_r=None, segments=4, curve=2):
        t0 = time.time()
        self.curve = curve
        self.car, self.P, self.NB = car, int(car.NP), int(car.NB)
        self.eps, self.max_level, self.vis_level, self.footprint = eps, max_level, vis_level, footprint
        self.kernel = kernel
        self.eps_r, self.max_r, self.side = (eps if eps_r is None else eps_r), (max_level if max_r is None else max_r), segments
        dev = car.device
        self.occ = occluders(car)
        # bounding spheres of the blockers (world): the objects and the light
        centre = [torch.linalg.inv(inv)[:3, 3] for _, _, inv in self.occ] + [torch.tensor([0., 0., 2.38], dtype=DT, device=dev)]
        radius = [float(torch.linalg.inv(inv)[:3, :3].norm(dim=0).max()) * (1. if kind == "sphere" else math.sqrt(3.)) for kind, _, inv in self.occ] + [.3 * math.sqrt(2.)]
        self.bound_c, self.bound_r = torch.stack([c.to(DT) for c in centre]), torch.tensor(radius, dtype=DT, device=dev)
        g4 = (torch.arange(segments, dtype=DT) + .5) / segments - .5
        ua, va = torch.meshgrid(g4, g4, indexing="ij")
        perm = torch.tensor([(7 * q + 3) % (segments * segments) for q in range(segments * segments)])
        self.offsets = [(float(ua.reshape(-1)[q]), float(va.reshape(-1)[q]), float(ua.reshape(-1)[perm[q]]), float(va.reshape(-1)[perm[q]]))
                        for q in range(segments * segments)]
        self.near = 0
        self.planar = torch.tensor([f[1] == "rect" for f in car._faces], device=dev)[car.patch_face]
        self.obin = 2 * math.pi / self.NB
        P, n0 = self.P, 1 << r0
        g = torch.arange(n0, device=dev)
        ri, rj = torch.meshgrid(g, g, indexing="ij")
        rp = torch.arange(P, device=dev).repeat_interleave(n0 * n0)
        ri, rj = ri.reshape(-1).repeat(P), rj.reshape(-1).repeat(P)
        a = torch.arange(len(rp), device=dev).repeat_interleave(P)
        sp = torch.arange(P, device=dev).repeat(len(rp))
        keep = rp[a] != sp
        a, sp = a[keep], sp[keep]
        zero = torch.zeros_like(sp)
        cand = [rp[a], torch.full_like(sp, r0), ri[a], rj[a], sp, zero, zero.clone(), zero.clone()]
        self.out = dict(row=[], col=[], coef=[], wx=[], wy=[], wa=[])
        self.leaves = self.tested = self.segments = self.passes = 0
        self.levels = torch.zeros(max_level + 1, max_level + 1, dtype=torch.long, device=dev)
        while len(cand[0]):
            self.passes += 1
            nxt = []
            for c0 in range(0, len(cand[0]), chunk):
                nxt.append(self._step([c[c0:c0 + chunk] for c in cand]))
            cand = [torch.cat([n[k] for n in nxt]) for k in range(8)]
        cat = {k: torch.cat(v) for k, v in self.out.items()}
        order = torch.argsort(cat["row"] // self.NB, stable=True)
        for k, v in cat.items():
            setattr(self, k, v[order])
        self.first = torch.searchsorted(self.row // self.NB, torch.arange(P + 1, device=dev))
        del self.out
        torch.cuda.synchronize()
        self.seconds = time.time() - t0

    # ------------------------------------------------------------------------------------------------ elements
    def _element(self, patch, level, i, j, du=0., dv=0.):
        s = .5 ** level.to(DT)
        u, v = (i.to(DT) + .5 + du) * s, (j.to(DT) + .5 + dv) * s
        half = torch.full_like(u, .5)
        point, _, _ = self.car.rays(patch, torch.zeros_like(patch), torch.stack((u, v, half, half), -1))
        return point, u, v

    def _frame(self, patch, point):
        _, _, _, t, b, n = self.car.locate(self.car.patch_surface[patch], point, patch=patch)
        return t, b, n

    def _visible(self, rp, sp, x, d):
        """Whether the segments x -> x + d are free of every object that holds neither end, and of the light."""
        self.segments += len(x)
        rs, ss = self.car.patch_surface[rp], self.car.patch_surface[sp]
        vis = ~light_hit(x, d)
        for kind, i, inv in self.occ:
            vis &= ~((rs != i) & (ss != i) & object_hit(kind, inv, x, d))
        return vis

    # ------------------------------------------------------------------------------------------------ refinement
    def _step(self, c):
        rp, rl, ri, rj, sp, sl, si, sj = c
        car = self.car
        x, ux, vx = self._element(rp, rl, ri, rj)
        y, uy, vy = self._element(sp, sl, si, sj)
        tx, bx, nx = self._frame(rp, x)
        ty, by, ny = self._frame(sp, y)
        ar, as_ = car.patch_area[rp].to(DT) / 4 ** rl.to(DT), car.patch_area[sp].to(DT) / 4 ** sl.to(DT)
        d = y - x
        r2 = (d * d).sum(-1)
        # conservative cull: both elements planar and one wholly behind the other's plane
        both = self.planar[rp] & self.planar[sp]
        slope = torch.sqrt((1 - (nx * ny).sum(-1) ** 2).clamp_min(0))
        behind = both & (((d * nx).sum(-1) + as_.sqrt() * slope <= 1e-9) | (-(d * ny).sum(-1) + ar.sqrt() * slope <= 1e-9))
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        lim = self.eps * self.obin
        need_s, need_r = (oh_s > lim) & (sl < self.max_level), (oh_r > self.eps_r * self.obin) & (rl < self.max_r)
        split_s = ~behind & need_s & ((oh_s >= oh_r) | ~need_r)
        split_r = ~behind & need_r & ~split_s
        leaf = ~behind & ~split_s & ~split_r
        w = d / r2.sqrt().clamp_min(1e-30)[:, None]
        cx, cy = (w * nx).sum(-1), -(w * ny).sum(-1)
        # a curved sender element may face the receiver in part although its centre does not: its cells decide below
        curved_s = ~self.planar[sp] & (self.kernel == "polygon") & (self.curve > 0)
        leaf &= ((cy > 1e-9) | curved_s) & ((cx > 1e-9) | (self.kernel == "polygon"))
        k = torch.nonzero(leaf)[:, 0]
        tau = torch.ones(len(k), dtype=DT, device=x.device)
        if len(k):
            self.tested += len(k)
            # only links whose bundle can meet a blocker's bound are tested, with stratified segments over both elements
            xk, dk = x[k], d[k]
            reach = torch.maximum(ar[k], as_[k]).sqrt() * .75
            tt = (((self.bound_c[None] - xk[:, None]) * dk[:, None]).sum(-1) / (dk * dk).sum(-1).clamp_min(1e-30)[:, None]).clamp(0, 1)
            gap = torch.linalg.norm(xk[:, None] + tt[..., None] * dk[:, None] - self.bound_c[None], dim=-1)
            m = torch.nonzero((gap <= self.bound_r[None] + reach[:, None]).any(1))[:, 0]
            self.near += len(m)
            if len(m):
                km = k[m]
                vis = torch.zeros(len(m), dtype=DT, device=x.device)
                for a, b, a2, b2 in self.offsets:
                    xs, _, _ = self._element(rp[km], rl[km], ri[km], rj[km], a, b)
                    ys, _, _ = self._element(sp[km], sl[km], si[km], sj[km], a2, b2)
                    vis = vis + self._visible(rp[km], sp[km], xs, ys - xs).to(DT)
                tau[m] = vis / len(self.offsets)
            part = (tau > 0) & (tau < 1)
            can_s, can_r = sl[k] < self.vis_level, rl[k] < self.vis_level
            vs = part & can_s & ((oh_s[k] >= oh_r[k]) | ~can_r)
            vr = part & can_r & ~vs
            split_s[k[vs]] = True
            split_r[k[vr]] = True
            done = ~(vs | vr) & (tau > 0)
            k, tau = k[done], tau[done]
        if len(k):
            exact = None
            if self.kernel == "polygon":
                corners = [self._element(sp[k], sl[k], si[k], sj[k], a, b)[0] - x[k] for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
                exact = polygon_projected(nx[k], torch.stack(corners, 1))
                kc = torch.nonzero(curved_s[k])[:, 0]
                if len(kc):
                    exact[kc] = self._curved(k[kc], sp, sl, si, sj, x, nx, ny, as_)
                seen = exact > 1e-12
                k, tau, exact = k[seen], tau[seen], exact[seen]
            self._emit(k, rp, rl, sp, sl, x, ux, vx, uy, vy, tx, bx, nx, ty, by, ny, w, cx, cy, r2, as_, tau, exact)
        # children
        out = []
        for mask, receiver in ((split_s, False), (split_r, True)):
            m = torch.nonzero(mask)[:, 0]
            for a in (0, 1):
                for b in (0, 1):
                    if receiver:
                        out.append([rp[m], rl[m] + 1, 2 * ri[m] + a, 2 * rj[m] + b, sp[m], sl[m], si[m], sj[m]])
                    else:
                        out.append([rp[m], rl[m], ri[m], rj[m], sp[m], sl[m] + 1, 2 * si[m] + a, 2 * sj[m] + b])
        return [torch.cat([o[q] for o in out]) for q in range(8)]

    def _curved(self, k, sp, sl, si, sj, x, nx, ny, as_):
        """Projected solid angle of curved sender elements: the element's chart cells (2^curve a side) as flat
        quadrilaterals, each one counted where it faces the point and scaled to the area of the surface it stands for."""
        m = 1 << self.curve
        grid = [[self._element(sp[k], sl[k], si[k], sj[k], a / m - .5, b / m - .5)[0] - x[k] for b in range(m + 1)]
                for a in range(m + 1)]
        total = torch.zeros(len(k), dtype=DT, device=x.device)
        cell = as_[k] / (m * m)
        for a in range(m):
            for b in range(m):
                V = torch.stack((grid[a][b], grid[a + 1][b], grid[a + 1][b + 1], grid[a][b + 1]), 1)
                nq = torch.linalg.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1])
                area = .5 * torch.linalg.norm(nq, dim=-1)
                nq = nq * torch.sign((nq * ny[k]).sum(-1))[:, None]
                facing = (V.mean(1) * nq).sum(-1) < 0
                total = total + polygon_projected(nx[k], V) * facing * cell / area.clamp_min(1e-300)
        return total

    def _emit(self, k, rp, rl, sp, sl, x, ux, vx, uy, vy, tx, bx, nx, ty, by, ny, w, cx, cy, r2, as_, tau, exact=None):
        car, NB, nz, nphi = self.car, self.NB, self.car.nz, self.car.nphi
        self.leaves += len(k)
        self.levels.view(-1).index_add_(0, rl[k] * (self.max_level + 1) + sl[k], torch.ones_like(k))
        pair = lambda v: torch.stack((1 - v, v), -1)
        proj = car.bin_projected.to(DT)
        ww = w[k]
        omega = cy[k].clamp_min(.05) * as_[k] / (r2[k] + as_[k] / math.pi)       # footprint size only when exact is given
        share = .25 ** rl[k].to(DT)                                              # receiver element's share of its patch
        G = (cx[k] * omega if exact is None else exact) * tau * share
        bo, _, _, _ = car.direction_coords(-ww, ty[k], by[k], ny[k])
        col = sp[k] * NB + bo
        wx = (pair(ux[k])[:, :, None] * pair(vx[k])[:, None, :]).reshape(-1, 4).float()
        wy = (pair(uy[k])[:, :, None] * pair(vy[k])[:, None, :]).reshape(-1, 4).float()
        o = self.out
        if not self.footprint:
            bi, zz, pp, _ = car.direction_coords(ww, tx[k], bx[k], nx[k])
            o["row"].append(rp[k] * NB + bi); o["col"].append(col); o["coef"].append((G / proj[bi]).float())
            o["wx"].append(wx); o["wy"].append(wy)
            o["wa"].append((pair(zz)[:, :, None] * pair(pp)[:, None, :]).reshape(-1, 4).float())
            return
        # footprint: a box of the element's solid angle around its direction in the (cos, azimuth) plane
        dev = ww.device
        rings = torch.arange(nz, dtype=DT, device=dev)
        offs = torch.tensor([-1., 0., 1.], dtype=DT, device=dev)
        z = (ww * nx[k]).sum(-1).clamp(0, 1)
        phf = (torch.atan2((ww * bx[k]).sum(-1), (ww * tx[k]).sum(-1)) + math.pi) / (2 * math.pi)
        sin = torch.sqrt((1 - z * z).clamp_min(0)).clamp_min(.05)
        ap = (omega.sqrt() / 2 / sin / (2 * math.pi)).clamp(max=.5 / nphi)        # half width in turns, at most half a bin
        az = omega / (4 * ap * 2 * math.pi)                                      # half width in cos
        zlo = torch.maximum((z - az).clamp(0, 1)[:, None], rings[None] / nz)
        zhi = torch.minimum((z + az).clamp(0, 1)[:, None], (rings[None] + 1) / nz)
        fz = (zhi * zhi - zlo * zlo).clamp_min(0)                                # projected measure of the overlap [n, nz]
        empty = fz.sum(1) <= 0
        if bool(empty.any()):                                                    # degenerate box: the direction's own ring
            ring = torch.clamp(torch.floor(z * nz), 0, nz - 1).long()
            fz[empty, ring[empty]] = 1.
        fz = fz / fz.sum(1, keepdim=True)
        z0, z1 = rings[None] / nz, (rings[None] + 1) / nz
        zzc = (((zhi * zhi + zlo * zlo) / 2 - z0 * z0) / (z1 * z1 - z0 * z0)).clamp(0, 1)
        kk = torch.clamp(torch.floor(phf * nphi), 0, nphi - 1)
        e0 = (kk[:, None] + offs[None]) / nphi
        plo, phi = torch.maximum((phf - ap)[:, None], e0), torch.minimum((phf + ap)[:, None], e0 + 1 / nphi)
        fp = (phi - plo).clamp_min(0)
        none = fp.sum(1) <= 0
        fp[none, 1] = 1.
        fp = fp / fp.sum(1, keepdim=True)
        ppc = (((plo + phi) / 2 - e0) * nphi).clamp(0, 1)
        kb = torch.remainder(kk[:, None] + offs[None], nphi).long()
        f = fz[:, :, None] * fp[:, None, :]                                      # [n, nz, 3]
        bins = torch.arange(nz, device=dev)[None, :, None] * nphi + kb[:, None, :]
        ia, ir, io = torch.nonzero(f > 1e-6, as_tuple=True)
        be = bins[ia, ir, io]
        o["row"].append(rp[k][ia] * NB + be); o["col"].append(col[ia])
        o["coef"].append((G[ia] * f[ia, ir, io] / proj[be]).float())
        o["wx"].append(wx[ia]); o["wy"].append(wy[ia])
        o["wa"].append((pair(zzc[ia, ir])[:, :, None] * pair(ppc[ia, io])[:, None, :]).reshape(-1, 4).float())

    # ------------------------------------------------------------------------------------------------ as Relation
    def radiance(self, O, sel=slice(None)):
        return torch.einsum("rcn,rn->rc", O[self.col[sel]], self.wy[sel]) * self.coef[sel, None]

    def gather(self, O):
        v = self.radiance(O)[:, :, None] * self.wx[:, None, :]
        return 4 * torch.zeros((self.P * self.NB, 3, 4), device=v.device, dtype=v.dtype).index_add_(0, self.row, v)

    def gather_full(self, O, patches):
        a, b = int(self.first[patches[0]]), int(self.first[patches[-1] + 1])
        sel = slice(a, b)
        full = (self.wx[sel][:, :, None] * self.wa[sel][:, None, :]).reshape(-1, 1, 16)
        row = self.row[sel] - int(patches[0]) * self.NB
        out = torch.zeros((len(patches) * self.NB, 3, 16), device=full.device).index_add_(0, row, self.radiance(O, sel)[:, :, None] * full)
        return 16 * out.view(len(patches), self.NB, 3, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--poses", nargs="+", default=["rest", "both"])
    ap.add_argument("--reference", type=int, default=256)
    ap.add_argument("--reference-seeds", type=int, default=1)
    ap.add_argument("--variants", nargs="+", default=["0.5,5,3,1"], help="eps,max_level,vis_level,r0[,p for point bins]")
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)                 # the held placements of build_records.py
    room = B.Room()
    net = Fixed().cuda()
    net.rho = room.local.x[:, 1:4]
    P, NB = room.local.P, 64
    w = room.local.share
    rel = lambda x, y: round(100 * float((x - y).norm() / y.norm()), 2)
    rows = []
    for name in a.poses:
        d = torch.load(REC / f"{name}.pt", weights_only=False)
        u = B.Unit(room, d)
        target = .5 * (u.target.float() + d["again"].cuda().float())
        u.target = None
        mp, total = target.sum((1, 2)), float(target.sum())
        del target, d
        fx = L.fixture("P", name)
        car = fx.carrier
        stored = u.relation
        with torch.no_grad():
            f = net.factors(room.local)
            X = torch.einsum("qckr,qrc->qck", f["c"], u.moments.reshape(P * NB, 5, 3)).view(P, NB, 3, 1).sum(1) / room.local.area[:, None, None]
            O = torch.einsum("qckn,qck->qcn", f["d"], X.repeat_interleave(NB, 0))
            ones = torch.ones(P * NB, 3, 4, device="cuda")

            def measure(tag, relation, extra=None):
                I = relation.gather(O).mean(2).view(P, NB, 3)
                cover = relation.gather(ones)[:, 0, :].mean(1).view(P, NB)
                u.relation = relation
                o = B.SCALE * B.outgoing("L", net, room, u)
                view = dict(I=I, Ip=(I * w[None, :, None]).sum(1), ob=o.sum(2), op=o.sum((1, 2)), cover=cover)
                del o
                torch.cuda.empty_cache()
                return view

            # the traced reference: the mean over independent record sets (its own noise is reported as `reference_noise`)
            R, first, second = None, None, None
            for q in range(a.reference_seeds):
                rec = CouplingRecords(car, a.reference, 777001 + q)
                rec.build(fx.adapter, car)
                ref = Relation.of(SenderEndpoints(rec), rec)
                V = measure("reference", ref)
                del ref, rec
                if q < 2:
                    first, second = (V["I"], second) if q == 0 else (first, V["I"])
                R = V if R is None else {k: R[k] + V[k] for k in R}
                torch.cuda.empty_cache()
            R = {k: v / a.reference_seeds for k, v in R.items()}
            noise = None if second is None else round(rel(second, first) / math.sqrt(2 * a.reference_seeds), 2)
            del first, second
            L.release()
            arms = [("records 64 per address", stored, {})]
            for v in a.variants:
                if v[:2] in ("b:", "f:"):               # the block form of links_blocks.py, or its Dr.Jit kernels (links_fused.py)
                    from links_blocks import BlockLinks
                    from links_fused import FusedLinks
                    p = v[2:].split(",")
                    kind = BlockLinks if v[0] == "b" else FusedLinks
                    hl = kind(car, eps=float(p[0]), max_level=int(p[1]), vis_level=int(p[2]), r0=int(p[3]), eps_r=float(p[4]), max_r=int(p[5]),
                              **({} if v[0] == "b" else dict(chunk=1 << 21)))
                    arms.append((f"{'blocks' if v[0] == 'b' else 'fused'} {v[2:]}", hl, dict(leaves=hl.stats["leaves"], entries=len(hl.row),
                                                                                          build_s=round(hl.seconds, 2), tables_s=round(hl.table_seconds, 2))))
                    continue
                p = v.split(",")
                hl = HLinks(car, eps=float(p[0]), max_level=int(p[1]), vis_level=int(p[2]), r0=int(p[3]),
                            eps_r=float(p[4]) if len(p) > 4 else None, max_r=int(p[5]) if len(p) > 5 else None)
                arms.append((f"links {v}", hl,
                             dict(leaves=hl.leaves, entries=len(hl.row), build_s=round(hl.seconds, 2), passes=hl.passes,
                                  segments=hl.segments, tested=hl.tested, near=hl.near)))
            for tag, relation, extra in arms:
                V = measure(tag, relation)
                row = dict(pose=name, arm=tag, incident_bin=rel(V["I"], R["I"]), incident_patch=rel(V["Ip"], R["Ip"]),
                           state_bin=rel(V["ob"], R["ob"]), state_patch=rel(V["op"], R["op"]),
                           flux=round(float(V["op"].sum() / R["op"].sum()), 4),
                           empty=round(100 * float(((V["cover"] <= 0) & (R["cover"] > 0)).float().mean()), 2),
                           target_patch=rel(V["op"], mp), target_patch_reference=rel(R["op"], mp),
                           reference_noise_bin=noise, **extra)
                rows.append(row)
                print(json.dumps(row), flush=True)
                del V
            del arms, stored, u
            torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(dict(reference_per_address=a.reference, reference_seeds=a.reference_seeds, rows=rows,
                                           peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
