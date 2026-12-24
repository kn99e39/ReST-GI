"""WL145 development probe (not a protocol): the link relation of links_dev.py in a form that can be updated in part.

Every surface element (a cell of a patch's chart at some level) is tabulated once in the rest frame of its surface:
centre, normal, tangent and the cell corners. A pose is then a rigid map per surface, and nothing in the build calls
the carrier's chart functions.

The build has two stages.
  geometry leaves  candidate links (receiver element, sender element) are split until both elements are small as seen
                   from the other one. This depends only on the two surfaces and their relative pose.
  entries          each geometry leaf gets its closed-form term and the visible share of its segments, tested against
                   the blockers whose bound its bundle can meet (splitting further while partly blocked). The entries of
                   a leaf depend on the leaf and on those blockers only.

``update`` after a rigid edit therefore rebuilds the geometry leaves of the links that have the moved surface at one
end, re-evaluates the other leaves whose bundle meets the moved surface's bound before or after the edit, and keeps
every other entry as it is.

    python links_blocks.py <out.json> --from rest --to cube_turn [--objects cube] [--repeat 3]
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
from lib145 import L, torch                                                     # noqa: E402
from links_dev import DT, polygon_projected                                    # noqa: E402
from coflo.geometry.surfaces import _stretch                                    # noqa: E402

LIGHT = dict(z=2.38, half=.3)                    # the room fixture's light (a rectangle facing down): a blocker


def segment_hits(kind, inv, x, d):
    """Whether the segments x + s d, 0 <= s <= 1, meet a blocker: the unit sphere, the [-1, 1]^3 box or the [-1, 1]^2
    rectangle in the plane z = 0 of its own frame (``inv``: world to that frame)."""
    xo = x @ inv[:3, :3].T + inv[:3, 3]
    do = d @ inv[:3, :3].T
    if kind == "sphere":
        s = (-(xo * do).sum(-1) / (do * do).sum(-1).clamp_min(1e-30)).clamp(0, 1)
        c = xo + s[..., None] * do
        return (c * c).sum(-1) < 1 - 1e-9
    if kind == "rect":
        dz = do[..., 2]
        s = -xo[..., 2] / torch.where(dz.abs() < 1e-30, torch.full_like(dz, 1e-30), dz)
        p = xo + s[..., None] * do
        return (s > 1e-9) & (s < 1 - 1e-9) & (p[..., 0].abs() <= 1) & (p[..., 1].abs() <= 1)
    safe = torch.where(do.abs() < 1e-30, torch.full_like(do, 1e-30), do)
    a, b = (-1 - xo) / safe, (1 - xo) / safe
    near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
    return (near < far - 1e-9) & (far > 1e-9) & (near < 1 - 1e-9)


class Elements:
    """Rest-frame tables of the chart cells of every patch, levels 0 .. L: centre, normal, tangent; cell corners."""

    def __init__(self, car, L):
        dev, P = car.device, int(car.NP)
        self.L, self.P = L, P
        surf = car.patch_surface
        inv = torch.linalg.inv(torch.stack([car.rest_pose(s.shape_id) for s in car.specs]))
        Ri, ti = inv[:, :3, :3], inv[:, :3, 3]
        half = lambda n: torch.full((n,), .5, dtype=DT, device=dev)
        cen, nor, tan, cor = [], [], [], []
        self.ebase, self.cbase = [0], [0]
        for l in range(L + 1):
            m = 1 << l
            g = torch.arange(m, device=dev)
            p = torch.arange(P, device=dev).repeat_interleave(m * m)
            i, j = g.repeat_interleave(m).repeat(P), g.repeat(m).repeat(P)
            q = torch.stack(((i.to(DT) + .5) / m, (j.to(DT) + .5) / m, half(len(p)), half(len(p))), -1)
            x, _, _ = car.rays(p, torch.zeros_like(p), q)
            _, _, _, t, _, n = car.locate(surf[p], x, patch=p)
            s = surf[p]
            cen.append(torch.einsum("nij,nj->ni", Ri[s], x) + ti[s])
            nor.append(torch.einsum("nij,nj->ni", Ri[s], n))
            tan.append(torch.einsum("nij,nj->ni", Ri[s], t))
            self.ebase.append(self.ebase[-1] + len(p))
            g = torch.arange(m + 1, device=dev)
            p = torch.arange(P, device=dev).repeat_interleave((m + 1) ** 2)
            a, b = g.repeat_interleave(m + 1).repeat(P), g.repeat(m + 1).repeat(P)
            q = torch.stack((a.to(DT) / m, b.to(DT) / m, half(len(p)), half(len(p))), -1)
            x, _, _ = car.rays(p, torch.zeros_like(p), q)
            s = surf[p]
            cor.append(torch.einsum("nij,nj->ni", Ri[s], x) + ti[s])
            self.cbase.append(self.cbase[-1] + len(p))
        self.centre, self.normal, self.tangent, self.corner = (torch.cat(v) for v in (cen, nor, tan, cor))
        self.ebase = torch.tensor(self.ebase, device=dev)
        self.cbase = torch.tensor(self.cbase, device=dev)

    def index(self, p, l, i, j):
        return self.ebase[l] + (p << (2 * l)) + (i << l) + j

    def corners(self, p, l, i, j, span=1):
        """Indices [n, (span + 1)^2] of the corner grid of a cell, at level l + log2(span) of the corner table."""
        n = (torch.ones_like(l) << l) + 1
        base = self.cbase[l] + p * n * n
        k = torch.arange(span + 1, device=p.device)
        a, b = (i[:, None] + k[None])[:, :, None], (j[:, None] + k[None])[:, None, :]
        return (base[:, None, None] + a * n[:, None, None] + b).reshape(len(p), -1)


class BlockLinks:
    """The link relation of one carrier; gather / gather_full as Relation; ``update`` after rigid edits."""

    def __init__(self, car, eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2, segments=4, curve=2,
                 chunk=1 << 19, keys=False, tables=None, free=None, ordered=True):
        """free: shape ids of the carrier's free-standing rectangles (they block, like the objects). Default: the room
        fixture's light, which is then not a carrier surface and only blocks."""
        t0 = time.perf_counter()
        self.car, self.P, self.NB = car, int(car.NP), int(car.NB)
        self.eps, self.max_level, self.vis_level, self.eps_r, self.max_r = eps, max_level, vis_level, eps_r, max_r
        self.curve, self.chunk, self.keys, self.ordered = curve, chunk, keys, ordered
        dev = car.device
        self.obin = 2 * math.pi / self.NB
        self.surf = car.patch_surface
        self.area = car.patch_area.to(DT)
        self.planar = torch.tensor([f[1] == "rect" for f in car._faces], device=dev)[car.patch_face]
        self.tab = tables or Elements(car, max(max_level, vis_level))
        self.table_seconds = time.perf_counter() - t0
        g = (torch.arange(segments, dtype=DT, device=dev) + .5) / segments
        fu, fv = (v.reshape(-1) for v in torch.meshgrid(g, g, indexing="ij"))
        perm = torch.tensor([(7 * q + 3) % (segments * segments) for q in range(segments * segments)], device=dev)
        bil = lambda u, v: torch.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), -1)   # corner order of Elements
        self.Wr, self.Ws = bil(fu, fv), bil(fu[perm], fv[perm])
        self.ring = torch.tensor([0, 1, 3, 2], device=dev)                       # the four corners in cyclic order
        # blockers: the analytic objects of the carrier and the light
        self.blockers = [(s.kind, i) for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]
        self.blockers += [("rect", -1)] if free is None else [("rect", car.index[n]) for n in free]
        self.light_inv = torch.tensor([[1 / LIGHT["half"], 0, 0, 0], [0, 1 / LIGHT["half"], 0, 0], [0, 0, 1, -LIGHT["z"]],
                                       [0, 0, 0, 1]], dtype=DT, device=dev)
        n0 = 1 << r0
        g = torch.arange(n0, device=dev)
        rp = torch.arange(self.P, device=dev).repeat_interleave(n0 * n0)
        ri, rj = g.repeat_interleave(n0).repeat(self.P), g.repeat(n0).repeat(self.P)
        a = torch.arange(len(rp), device=dev).repeat_interleave(self.P)
        sp = torch.arange(self.P, device=dev).repeat(len(rp))
        keep = rp[a] != sp
        a, sp = a[keep], sp[keep]
        zero = torch.zeros_like(sp)
        self.roots = torch.stack((rp[a], torch.full_like(sp, r0), ri[a], rj[a], sp, zero, zero, zero))
        self.times = {}
        self._pose()
        self._clock("pose")
        self.leaf = self._refine(self.roots)
        self._clock("geometry")
        n = self.leaf.shape[1]
        self.near = torch.zeros((n, len(self.blockers)), dtype=torch.bool, device=dev)
        self.cache = torch.zeros((n, 8), dtype=DT, device=dev)
        self.ent = self._evaluate(self.leaf, torch.arange(n, device=dev))
        self._clock("entries")
        self._finish()
        self._clock("index")
        self.seconds = time.perf_counter() - t0 - self.table_seconds
        self.stats = dict(roots=self.roots.shape[1], leaves=n, entries=len(self.row))

    def _clock(self, name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[name] = self.times.get(name, 0.) + now - getattr(self, "_t", now)
        self._t = now

    # ------------------------------------------------------------------------------------------------ poses
    def _pose(self):
        car = self.car
        if not hasattr(self, "_unstretch"):                       # rest frame of an analytic surface: its stretch, fixed
            self._unstretch = {i: torch.linalg.inv(_stretch(sp.to_world).to(car.device)) for i, sp in enumerate(car.specs)
                               if i not in car._charts}
            self._factor = torch.tensor([dict(sphere=1., box=math.sqrt(3.), rect=math.sqrt(2.))[kind] for kind, _ in self.blockers],
                                        dtype=DT, device=car.device)
        pose = torch.stack([car._matrices[i][0] @ self._unstretch[i] if i in self._unstretch else car.rest_pose(sp.shape_id)
                            for i, sp in enumerate(car.specs)])
        self.R, self.t = pose[:, :3, :3].contiguous(), pose[:, :3, 3].contiguous()
        self.inv = [self.light_inv if i < 0 else car._matrices[i][1] for _, i in self.blockers]
        m = torch.linalg.inv(torch.stack(self.inv))
        self.bound_c = m[:, :3, 3].contiguous()
        self.bound_r = m[:, :3, :3].norm(dim=1).amax(1) * self._factor
        self.block_surface = torch.tensor([i for _, i in self.blockers], device=car.device)
        self._t = time.perf_counter()

    def _points(self, p, l, i, j, frame=False):
        e, s = self.tab.index(p, l, i, j), self.surf[p]
        R = self.R[s]
        x = torch.einsum("nij,nj->ni", R, self.tab.centre[e]) + self.t[s]
        n = torch.einsum("nij,nj->ni", R, self.tab.normal[e])
        if not frame:
            return x, n
        t = torch.einsum("nij,nj->ni", R, self.tab.tangent[e])
        return x, n, t, torch.linalg.cross(n, t)

    def _corners(self, p, l, i, j, span=1):
        s = self.surf[p]
        return torch.einsum("nij,nkj->nki", self.R[s], self.tab.corner[self.tab.corners(p, l, i, j, span)]) + self.t[s][:, None]

    # ------------------------------------------------------------------------------------------------ geometry leaves
    def _decide(self, c):
        """One candidate batch -> (is a geometry leaf, split the sender, split the receiver)."""
        rp, rl, ri, rj, sp, sl, si, sj = c
        x, nx = self._points(rp, rl, ri, rj)
        y, ny = self._points(sp, sl, si, sj)
        ar, as_ = self.area[rp] / 4 ** rl.to(DT), self.area[sp] / 4 ** sl.to(DT)
        d = y - x
        r2 = (d * d).sum(-1)
        # conservative cull: both elements planar and one wholly behind the other's plane
        both = self.planar[rp] & self.planar[sp]
        slope = torch.sqrt((1 - (nx * ny).sum(-1) ** 2).clamp_min(0))
        behind = both & (((d * nx).sum(-1) + as_.sqrt() * slope <= 1e-9) | (-(d * ny).sum(-1) + ar.sqrt() * slope <= 1e-9))
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        need_s, need_r = (oh_s > self.eps * self.obin) & (sl < self.max_level), (oh_r > self.eps_r * self.obin) & (rl < self.max_r)
        split_s = ~behind & need_s & ((oh_s >= oh_r) | ~need_r)
        split_r = ~behind & need_r & ~split_s
        # a curved sender element may face the receiver in part although its centre does not: its cells decide later
        cy = -(d * ny).sum(-1)
        leaf = ~behind & ~split_s & ~split_r & ((cy > 1e-9 * r2.sqrt()) | ~self.planar[sp])
        return leaf, split_s, split_r

    @staticmethod
    def _children(c, mask, receiver, extra=None):
        m = torch.nonzero(mask)[:, 0]
        n = len(m)
        if not n:
            return None, None
        k = c[:, m].repeat(1, 4)                                    # the four children, child by child
        q = torch.arange(4, device=c.device).repeat_interleave(n)
        o = 0 if receiver else 4
        k[o + 1] += 1
        k[o + 2] = 2 * k[o + 2] + (q >> 1)
        k[o + 3] = 2 * k[o + 3] + (q & 1)
        return k, (None if extra is None else extra[m].repeat(4))

    def _refine(self, cand, owner=None):
        """Candidates [8, n] -> geometry leaves [8, m] (and their owners, when given)."""
        leaves, owners = [], []
        while cand.shape[1]:
            nxt, nown = [], []
            for c0 in range(0, cand.shape[1], self.chunk << 1):
                c = cand[:, c0:c0 + (self.chunk << 1)]
                o = None if owner is None else owner[c0:c0 + (self.chunk << 1)]
                leaf, split_s, split_r = self._decide(c)
                leaves.append(c[:, leaf])
                if o is not None:
                    owners.append(o[leaf])
                for mask, receiver in ((split_s, False), (split_r, True)):
                    k, ko = self._children(c, mask, receiver, o)
                    if k is not None:
                        nxt.append(k)
                        nown.append(ko)
            cand = torch.cat(nxt, 1) if nxt else cand[:, :0]
            owner = torch.cat(nown) if nxt and owner is not None else owner
        out = torch.cat(leaves, 1) if leaves else cand
        return out if owner is None else (out, torch.cat(owners) if owners else owner[:0])

    # ------------------------------------------------------------------------------------------------ entries
    def _bundle(self, x, d, rr, rs, columns=None):
        """Whether the bundle of segments from the ball (x, rr) to the ball (x + d, rs) can meet each blocker's bound:
        the least distance from the bound's centre to the cone of balls along the segment (conservative, closed form)."""
        bc = self.bound_c if columns is None else self.bound_c[columns]
        br = self.bound_r if columns is None else self.bound_r[columns]
        e = bc[None] - x[:, None]
        l2 = (d * d).sum(-1).clamp_min(1e-30)[:, None]
        s0 = (e * d[:, None]).sum(-1) / l2
        g2 = ((e * e).sum(-1) - s0 * s0 * l2).clamp_min(0)
        delta = (rs - rr)[:, None]
        room = l2 - delta * delta
        s = torch.where(room > 1e-12 * l2, s0 + delta * torch.sqrt(g2 / (l2 * room.clamp_min(1e-300))), (delta > 0).to(DT).expand_as(s0))
        s = s.clamp(0, 1)
        return torch.sqrt(g2 + l2 * (s - s0) ** 2) - rr[:, None] - s * delta <= br[None]

    def _evaluate(self, leaf, owner):
        """Geometry leaves [8, n] with ids ``owner`` -> entries. Writes the leaves' bundle data and blocker flags."""
        out = dict(row=[], col=[], coef=[], wx=[], wy=[], wa=[], owner=[], key=[], cell=[])
        first = True
        while leaf.shape[1]:
            nxt, nown = [], []
            for c0 in range(0, leaf.shape[1], self.chunk):
                k, ko = self._entries(leaf[:, c0:c0 + self.chunk], owner[c0:c0 + self.chunk], out, first)
                if k is not None:
                    nxt.append(k)
                    nown.append(ko)
            first = False
            if not nxt:
                break
            leaf, owner = self._refine(torch.cat(nxt, 1), torch.cat(nown))
        dev = self.car.device
        empty = dict(row=torch.long, col=torch.long, coef=torch.float32, wx=torch.float32, wy=torch.float32, wa=torch.float32,
                     owner=torch.long, key=torch.long, cell=torch.int32)
        return {k: (torch.cat(v) if v else torch.zeros((0, 4) if k in ("wx", "wy", "wa") else (0,), dtype=empty[k], device=dev))
                for k, v in out.items()}

    def _entries(self, c, own, out, first):
        rp, rl, ri, rj, sp, sl, si, sj = c
        x, nx, tx, bx = self._points(rp, rl, ri, rj, True)
        y, ny, ty, by = self._points(sp, sl, si, sj, True)
        ar, as_ = self.area[rp] / 4 ** rl.to(DT), self.area[sp] / 4 ** sl.to(DT)
        d = y - x
        r2 = (d * d).sum(-1)
        rc, sc = self._corners(rp, rl, ri, rj), self._corners(sp, sl, si, sj)
        rr, rs_ = torch.linalg.norm(rc - x[:, None], dim=-1).amax(1), torch.linalg.norm(sc - y[:, None], dim=-1).amax(1)
        near = self._bundle(x, d, rr, rs_)
        if first:                                                  # the geometry leaves themselves
            self.near[own] = near
            self.cache[own] = torch.cat((x, d, rr[:, None], rs_[:, None]), 1)
        rs, ss = self.surf[rp], self.surf[sp]
        near = near & (rs[:, None] != self.block_surface[None]) & (ss[:, None] != self.block_surface[None])
        tau = torch.ones(len(rp), dtype=DT, device=x.device)
        m = torch.nonzero(near.any(1))[:, 0]
        if len(m):
            xs = torch.einsum("qk,nkc->nqc", self.Wr, rc[m])
            ds = torch.einsum("qk,nkc->nqc", self.Ws, sc[m]) - xs
            vis = torch.ones(xs.shape[:2], dtype=torch.bool, device=x.device)
            for b, (kind, _) in enumerate(self.blockers):                  # each blocker on the links that can meet it
                q = torch.nonzero(near[m, b])[:, 0]
                if len(q):
                    vis[q] &= ~segment_hits(kind, self.inv[b], xs[q], ds[q])
            tau[m] = vis.to(DT).mean(1)
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        part = (tau > 0) & (tau < 1)
        can_s, can_r = sl < self.vis_level, rl < self.vis_level
        vs = part & can_s & ((oh_s >= oh_r) | ~can_r)
        vr = part & can_r & ~vs
        k = torch.nonzero(~(vs | vr) & (tau > 0))[:, 0]
        if len(k):
            exact = polygon_projected(nx[k], sc[k][:, self.ring] - x[k, None])
            kc = torch.nonzero(~self.planar[sp[k]])[:, 0]
            if len(kc):
                q = k[kc]
                exact[kc] = self._curved(sp[q], sl[q], si[q], sj[q], x[q], nx[q], ny[q], as_[q])
            seen = exact > 1e-12
            k, exact = k[seen], exact[seen]
            self._emit(out, c[:, k], own[k], x[k], d[k], r2[k], as_[k], tx[k], bx[k], nx[k], ty[k], by[k], ny[k], tau[k], exact)
        kids, kown = [], []
        for mask, receiver in ((vs, False), (vr, True)):
            a, b = self._children(c, mask, receiver, own)
            if a is not None:
                kids.append(a)
                kown.append(b)
        return (torch.cat(kids, 1), torch.cat(kown)) if kids else (None, None)

    def _curved(self, sp, sl, si, sj, x, nx, ny, as_):
        """Projected solid angle of curved sender elements: the element's chart cells as flat quadrilaterals, each one
        counted where it faces the point and scaled to the area of the surface it stands for."""
        total = torch.zeros(len(sp), dtype=DT, device=x.device)
        sub = (self.curve - sl).clamp(0, self.tab.L)                  # cells at level ``curve`` (the element itself beyond)
        for s in torch.unique(sub).tolist():
            q = torch.nonzero(sub == s)[:, 0]
            m = 1 << s
            grid = self._corners(sp[q], sl[q] + s, si[q] << s, sj[q] << s, m).view(len(q), m + 1, m + 1, 3) - x[q, None, None]
            cell = as_[q] / (m * m)
            acc = torch.zeros(len(q), dtype=DT, device=x.device)
            for a in range(m):
                for b in range(m):
                    V = torch.stack((grid[:, a, b], grid[:, a + 1, b], grid[:, a + 1, b + 1], grid[:, a, b + 1]), 1)
                    nq = torch.linalg.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1])
                    area = .5 * torch.linalg.norm(nq, dim=-1)
                    nq = nq * torch.sign((nq * ny[q]).sum(-1))[:, None]
                    facing = (V.mean(1) * nq).sum(-1) < 0
                    acc = acc + polygon_projected(nx[q], V) * facing * cell / area.clamp_min(1e-300)
            total[q] = acc
        return total

    def _emit(self, o, c, own, x, d, r2, as_, tx, bx, nx, ty, by, ny, tau, exact):
        rp, rl, ri, rj, sp, sl, si, sj = c
        car, NB, nz, nphi = self.car, self.NB, self.car.nz, self.car.nphi
        dev = x.device
        pair = lambda v: torch.stack((1 - v, v), -1)
        proj = car.bin_projected.to(DT)
        ww = d / r2.sqrt().clamp_min(1e-30)[:, None]
        cy = -(ww * ny).sum(-1)
        omega = cy.clamp_min(.05) * as_ / (r2 + as_ / math.pi)                    # footprint size only
        G = exact * tau * .25 ** rl.to(DT)                                        # times the receiver element's share
        bo, _, _, _ = car.direction_coords(-ww, ty, by, ny)
        col = sp * NB + bo
        ux, vx = (ri.to(DT) + .5) * .5 ** rl.to(DT), (rj.to(DT) + .5) * .5 ** rl.to(DT)
        uy, vy = (si.to(DT) + .5) * .5 ** sl.to(DT), (sj.to(DT) + .5) * .5 ** sl.to(DT)
        wx = (pair(ux)[:, :, None] * pair(vx)[:, None, :]).reshape(-1, 4).float()
        wy = (pair(uy)[:, :, None] * pair(vy)[:, None, :]).reshape(-1, 4).float()
        # footprint: a box of the element's solid angle around its direction in the (cos, azimuth) plane
        rings = torch.arange(nz, dtype=DT, device=dev)
        offs = torch.tensor([-1., 0., 1.], dtype=DT, device=dev)
        z = (ww * nx).sum(-1).clamp(0, 1)
        phf = (torch.atan2((ww * bx).sum(-1), (ww * tx).sum(-1)) + math.pi) / (2 * math.pi)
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
        o["row"].append(rp[ia] * NB + be)
        o["col"].append(col[ia])
        o["coef"].append((G[ia] * f[ia, ir, io] / proj[be]).float())
        o["wx"].append(wx[ia])
        o["wy"].append(wy[ia])
        o["wa"].append((pair(zzc[ia, ir])[:, :, None] * pair(ppc[ia, io])[:, None, :]).reshape(-1, 4).float())
        o["owner"].append(own[ia])
        o["cell"].append(((rl[ia] << 16) | (ri[ia] << 8) | rj[ia]).to(torch.int32))      # the receiver element
        if self.keys:                                                            # identity of an entry: its link and bin
            key = rp
            for v, bits in ((rl, 3), (ri, 7), (rj, 7), (sp, 12), (sl, 3), (si, 7), (sj, 7)):
                key = (key << bits) | v
            o["key"].append((key[ia] << 6) | be)

    def _finish(self):
        """Order the entries by receiver patch (gather_full reads ranges of patches); not when ``ordered`` is off."""
        if not self.ordered:
            for k in ("row", "col", "coef", "wx", "wy", "wa", "cell"):
                setattr(self, k, self.ent[k])
            self.first = None
            return
        order = torch.argsort(self.ent["row"] // self.NB, stable=True)
        for k in ("row", "col", "coef", "wx", "wy", "wa", "cell"):
            setattr(self, k, self.ent[k][order])
        self.first = torch.searchsorted(self.row // self.NB, torch.arange(self.P + 1, device=self.row.device))

    # ------------------------------------------------------------------------------------------------ selective update
    def update(self):
        """Bring the relation to the carrier's current poses. Returns counts of what was rebuilt, re-evaluated, kept."""
        t0 = time.perf_counter()
        self.times = {}
        dev = self.car.device
        R0, t0_ = self.R, self.t
        self._pose()
        moved = ((self.R != R0).flatten(1).any(1) | (self.t != t0_).any(1))             # per surface
        mb = torch.nonzero(moved[self.block_surface.clamp_min(0)] & (self.block_surface >= 0))[:, 0]   # moved blockers
        leaf, n = self.leaf, self.leaf.shape[1]
        in_block = moved[self.surf[leaf[0]]] | moved[self.surf[leaf[4]]]
        if len(mb):
            now = self._bundle(self.cache[:, :3], self.cache[:, 3:6], self.cache[:, 6], self.cache[:, 7], mb)
            affected = ~in_block & (self.near[:, mb].any(1) | now.any(1))
        else:
            affected = torch.zeros(n, dtype=torch.bool, device=dev)
        self._clock("find")
        # leaves: those of the moved blocks are dropped and rebuilt from their root links
        keep = ~in_block
        remap = torch.cumsum(keep, 0) - 1
        roots = self.roots[:, moved[self.surf[self.roots[0]]] | moved[self.surf[self.roots[4]]]]
        new = self._refine(roots)
        self._clock("geometry")
        kept = int(keep.sum())
        again = remap[torch.nonzero(affected)[:, 0]]
        self.leaf = torch.cat((leaf[:, keep], new), 1)
        self.near = torch.cat((self.near[keep], torch.zeros((new.shape[1], len(self.blockers)), dtype=torch.bool, device=dev)))
        self.cache = torch.cat((self.cache[keep], torch.zeros((new.shape[1], 8), dtype=DT, device=dev)))
        # entries: those of dropped or affected leaves go, the rest stay as they are
        stay = ~(in_block | affected)[self.ent["owner"]]
        ids = torch.cat((again, torch.arange(kept, self.leaf.shape[1], device=dev)))
        fresh = self._evaluate(self.leaf[:, ids], ids)
        self._clock("entries")
        for k, v in self.ent.items():
            if k == "key" and not self.keys:
                continue
            v = v[stay]
            self.ent[k] = torch.cat((remap[v] if k == "owner" else v, fresh[k]))
        self._finish()
        self._clock("index")
        self.seconds = time.perf_counter() - t0
        return dict(moved_surfaces=int(moved.sum()), leaves=self.leaf.shape[1], leaves_rebuilt=int(new.shape[1]),
                    leaves_reevaluated=int(affected.sum()), leaves_kept=kept - int(affected.sum()),
                    entries=len(self.row), entries_kept=int(stay.sum()), entries_new=len(fresh["row"]))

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


def move(car, name, old, new):
    """Rigid edit of one object of the carrier: from rest-to-world pose ``old`` to ``new``."""
    i = car.index[name]
    step = torch.as_tensor(new @ B.np.linalg.inv(old), dtype=DT, device=car.device)
    car.set_pose(name, step @ car._matrices[i][0])


def same_entries(a, b):
    """Whether two relations hold the same entries, bit for bit (any order)."""
    if len(a.ent["key"]) != len(b.ent["key"]):
        return False, dict(count=(len(a.ent["key"]), len(b.ent["key"])))
    oa, ob = torch.argsort(a.ent["key"]), torch.argsort(b.ent["key"])
    diff = {}
    for k in ("key", "row", "col", "coef", "wx", "wy", "wa"):
        x, y = a.ent[k][oa], b.ent[k][ob]
        diff[k] = int((x != y).reshape(len(x), -1).any(1).sum())
    return not any(diff.values()), diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="rest")
    ap.add_argument("--to", nargs="+", default=["cube_turn"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--setting", default="1.0,6,2,1,4.0,2")
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    p = a.setting.split(",")
    cfg = dict(eps=float(p[0]), max_level=int(p[1]), vis_level=int(p[2]), r0=int(p[3]), eps_r=float(p[4]), max_r=int(p[5]), keys=True)
    rows = []
    for target in a.to:
        fx = L.fixture("P", a.start)
        car = fx.carrier
        tables = Elements(car, max(cfg["max_level"], cfg["vis_level"]))
        build = lambda: BlockLinks(car, tables=tables, **cfg)
        full0 = [build() for _ in range(a.repeat)]
        rel = full0[-1]
        row = dict(start=a.start, to=target, full_start_s=[round(r.seconds, 4) for r in full0], full_start_times={k: round(v, 4) for k, v in rel.times.items()},
                   **rel.stats)
        del full0
        moved = [n for n in L.POSES[target] if not (L.POSES[target][n] == L.POSES[a.start][n]).all()]
        for n in moved:
            move(car, n, L.POSES[a.start][n], L.POSES[target][n])
        torch.cuda.synchronize()
        counts = rel.update()
        row.update(moved=moved, update_s=round(rel.seconds, 4), update_times={k: round(v, 4) for k, v in rel.times.items()}, **{f"update_{k}": v for k, v in counts.items()})
        full1 = [build() for _ in range(a.repeat)]
        ok, diff = same_entries(rel, full1[-1])
        row.update(full_target_s=[round(r.seconds, 4) for r in full1], full_target_times={k: round(v, 4) for k, v in full1[-1].times.items()},
                   same_as_full_rebuild=ok, differing=diff)
        # and back again, from the updated relation (timing of a warm update)
        for n in moved:
            move(car, n, L.POSES[target][n], L.POSES[a.start][n])
        back = rel.update()
        row.update(update_back_s=round(rel.seconds, 4), update_back_entries_kept=back["entries_kept"])
        rows.append(row)
        print(json.dumps(row), flush=True)
        del rel, full1, tables
        L.release()
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(dict(setting=a.setting, rows=rows, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
