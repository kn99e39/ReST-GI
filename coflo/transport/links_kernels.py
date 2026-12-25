"""The link relation of ``coflo.transport.links`` in Dr.Jit kernels.

The relation, its rules and its selective update are those of ``LinkRelation``, which stays the reference (the tests compare the
two entry by entry, in double precision). There every round of splitting is some dozens of tensor operations over all links.
On a current GPU the arithmetic of a million links takes a fraction of a millisecond in single precision; what costs time
is the way there: tensors passed between operations, kernels recorded from Python. So a kernel follows a start link down
its tree of splits by itself, depth first, in a recorded loop (_Walk):

  _k_tree    root links, of all patches (a build from nothing) or of moved ones -> geometry leaves. This takes the two elements
             only. Where two patches touch the tree has more than a thousand leaves
  _k_see     geometry leaves, new ones and those that have to be evaluated again -> entries. A lane tests its pair's segments
             against the blockers, splits the pair or writes its entries, and takes the next pair until its tree is done
  _k_find    what an edit asks of the leaves there are. Those that start or end on a moved surface are dropped (their root
             links are followed anew). Those are evaluated again that end on a patch whose covered part has changed, for
             which a moved blocker meets other segments than before the edit, or, where the leaf was split for its
             visibility or the blocker is a mesh, whose bundle the blocker's bound can meet before or after it. All other
             leaves keep their entries

How many rows a lane writes shows only on the way: it has some of its own and gets more from an atomic counter (_Rows).

Storage. An entry is a row of ``data``: twelve numbers of 32 bits (COLUMNS), of which ``row``, ``col``, ``coef``, ``cell``,
``sender`` and ``ang`` are views; the hat weights of a generator's gather are derived from them. A leaf is a pair of element
addresses of 32 bits (``codes``). New rows take the places of dropped ones, so an update touches the rows that change.

Precision. The kernels work in single precision (``double=True`` for the reference's). Points of a scene of a few metres then lie
within a micrometre of their place. What must not depend on that has a margin above it: elements in one plane do not see each
other, a blocker is taken 1e-5 of its size smaller, so that segments that only touch it pass. The poses, and with them the
patches' corners and edges, are computed in double precision and rounded once, so an update meets the same numbers as a
build from nothing.

The surface data of the kernels (``Grids``): a patch of a plane is its corner, two edges and a frame; only curved patches
(sphere, mesh) have tables of points.
"""

import math
import time

import drjit as dr
import torch
from drjit.cuda import Float32, Float64, Int32 as I, Loop, UInt32 as U

from ..physical.interop import array as _data
from .links import DT, INSIDE, Elements, LinkRelation, ap_max, rest_frames

KINDS = ("sphere", "box", "rect", "mesh")
COLUMNS = ("row", "col", "cell", "sender", "owner", "coef", "zz", "hz", "pp", "hp", "zs", "ps")     # five integers, seven floats
WIDTH = len(COLUMNS)
SPLIT = 1 << 31                         # in a leaf's sender address: the leaf is split further for its visibility
OWN = 8                                 # rows that a lane has from the start (_Rows)


def _u(x):
    return U(_data(I, x.to(torch.int32)))


def pack(p, l, i, j):
    """Element (patch, level, i, j) as one number: 16 + 3 + 6 + 6 bits."""
    return (p << 15) | (l << 12) | (i << 6) | j


def unpack(code):
    return (code >> 15) & 0xffff, (code >> 12) & 7, (code >> 6) & 63, code & 63


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def sub(a, b):
    return [a[k] - b[k] for k in range(3)]


def norm(a):
    return dr.sqrt(dot(a, a))


def choose(mask, a, b):
    return [dr.select(mask, a[k], b[k]) for k in range(3)]


class Grids:
    """Rest-frame data of the patches, for elements of the levels 0 .. L. ``plane`` [NP, 5, 3]: corner, edges along u and
    v, normal and tangent of the flat patches. ``bent`` [curved patches, points, 3, 3]: point, normal and tangent of the curved ones
    at the nodes of the finest grid, which hold the corners of every level and the centres of all levels but the finest,
    then at the centres of the finest cells."""

    def __init__(self, car, L, dtype=torch.float32):
        dev, P = car.device, int(car.NP)
        if L > 6 or P > 1 << 16:
            raise ValueError("element addresses hold levels up to 6 and 65,536 patches")
        self.L, self.P = L, P
        self.flat = torch.tensor([f[1] == "rect" for f in car._faces], device=dev)[car.patch_face]
        p, c = torch.nonzero(self.flat)[:, 0], torch.nonzero(~self.flat)[:, 0]
        self.plane = torch.zeros((P, 5, 3), dtype=DT, device=dev)
        if len(p):
            at = lambda u, v: rest_frames(car, p, torch.full((len(p),), u, dtype=DT, device=dev), torch.full((len(p),), v, dtype=DT, device=dev))
            o, (_, n, t) = at(0., 0.)[0], at(.5, .5)                                 # (a corner of a box belongs to three faces)
            self.plane[p] = torch.stack((o, at(1., 0.)[0] - o, at(0., 1.)[0] - o, n, t), 1)
        self.curved = c
        self.row = torch.zeros(P, dtype=torch.long, device=dev)
        self.row[c] = torch.arange(len(c), device=dev)
        m = 1 << L
        node, mid = torch.arange(m + 1, device=dev).to(DT) / m, (torch.arange(m, device=dev).to(DT) + .5) / m
        square = lambda g: (g.repeat_interleave(len(g)), g.repeat(len(g)))
        u, v = (torch.cat(k) for k in zip(square(node), square(mid)))
        self.points = len(u)
        self.bent = torch.empty((len(c), self.points, 3, 3), dtype=dtype, device=dev)
        for k in torch.arange(len(c), device=dev).split(256):
            x = rest_frames(car, c[k].repeat_interleave(self.points), u.repeat(len(k)), v.repeat(len(k)))
            self.bent[k] = torch.stack(x, 1).view(len(k), self.points, 3, 3).to(dtype)
        self.profile = None if getattr(car, "uniform_measure", True) else torch.cat(Elements._profiles(car, L), 1)     # [NP, 2^(L+1) - 1]

    def box(self, patches):
        """Least and largest coordinates of the points of these patches in the rest frame."""
        flat = patches[self.flat[patches]]
        o, a, b = self.plane[flat][:, 0], self.plane[flat][:, 1], self.plane[flat][:, 2]
        x = torch.cat((o, o + a, o + b, o + a + b, self.bent[self.row[patches[~self.flat[patches]]], :, 0].reshape(-1, 3).to(DT)))
        return x.amin(0), x.amax(0)


class _Patch:
    """One end of a link in a kernel: the data of its patch."""


class _Walk:
    """The way of a lane through the tree of splits of its start link, depth first: the elements it is at, ``r`` and ``s`` (level, i, j);
    for every split on the way the child (two bits, the deepest split lowest) and whether it was the receiver's."""

    def __init__(self, r, s):
        self.r, self.s = r, s
        self.child, self.side, self.depth = U(0), U(0), I(0)

    def state(self):
        return (*self.r, *self.s, self.child, self.side, self.depth)

    def step(self, split_r, split_s):
        """On to the first child of a split, else to the next sibling of the deepest split that has one left. Returns whether there
        is a next pair."""
        (rl, ri, rj), (sl, si, sj) = self.r, self.s
        down = split_s | split_r
        up = dr.select(down, U(0), dr.minimum(dr.tzcnt(~self.child) >> 1, U(self.depth)))      # splits that are done
        up_r = dr.popcnt(self.side & ((U(1) << up) - 1))
        up_s = up - up_r
        depth = self.depth - I(up)
        more = down | (depth > 0)
        child, side = self.child >> (up + up), self.side >> up
        q, recv = (child & 3) + 1, dr.neq(side & 1, 0)
        follow = lambda i, bit, up_, mine, other: dr.select(down, dr.select(mine, i << 1, i), dr.select(other, ((i >> up_) & ~U(1)) | bit, i >> up_))
        ri, rj = follow(ri, (q >> 1) & 1, up_r, split_r, recv), follow(rj, q & 1, up_r, split_r, recv)
        si, sj = follow(si, (q >> 1) & 1, up_s, split_s, ~recv), follow(sj, q & 1, up_s, split_s, ~recv)
        self.r = dr.select(split_r, rl + 1, rl - up_r), ri, rj
        self.s = dr.select(split_s, sl + 1, sl - up_s), si, sj
        self.child = dr.select(down, child << 2, child + 1)
        self.side = dr.select(down, (side << 1) | dr.select(split_r, U(1), U(0)), side)
        self.depth = dr.select(down, depth + 1, depth)
        return more


class _Rows:
    """Rows of ``width`` numbers that the n lanes of a kernel write without knowing beforehand how many there will be. A lane has
    OWN rows from the start; ``room`` gives it ``more`` where the ones it has left do not do, from an atomic counter. A request takes
    the GPU a fraction of a nanosecond, but after it the lane goes its way apart from the others of its group of 32, and all
    the more so the deeper in the loops it asks: with a request for every row, in the loop that writes them, the link kernel
    took four times as long as without. What a lane leaves of its rows is noted.
    Dr.Jit 0.4 adds up the requests of a group of 32 lanes without looking which counter each of them asks, so two counters
    or places in one kernel lose rows: ``room`` stands at one place of a kernel."""

    def __init__(self, width, n, space, more):
        """space: rows there are beyond the lanes' own."""
        self.width, self.n, self.more, self.blocks = width, n, more, int(space) // more + 2
        size = OWN * n + more * self.blocks
        self.data, self.end = dr.empty(I, width * size), dr.opaque(U, size)
        self.count, self.rest = dr.zeros(U, 1), dr.zeros(I, n + self.blocks)               # rest: what is left, by place
        self.first, self.places = dr.opaque(U, n), dr.opaque(U, n + self.blocks)           # (no number of the launch may become part of the code)
        dr.eval(self.data, self.end, self.count, self.rest, self.first, self.places)
        self.place = dr.arange(U, n)                               # of a lane: the rows it is at (its own, or n + a block's number)
        self.at, self.left = self.place * OWN, dr.full(U, OWN, n)  # its next row, and how many are left there

    def state(self):
        return self.place, self.at, self.left

    def room(self, lanes, need):
        """Sees to it that these lanes have ``need`` (at most ``more``) rows left."""
        ask = lanes & (self.left < need)
        block = dr.scatter_inc(self.count, U(0), ask)
        dr.scatter(self.rest, I(self.left), self.place, ask & (self.place < self.places))
        self.place = dr.select(ask, self.first + block, self.place)
        self.at, self.left = dr.select(ask, self.first * OWN + block * self.more, self.at), dr.select(ask, U(self.more), self.left)

    def add(self, keep, values):
        """A row more for the lanes ``keep``. Rows beyond the space are not written."""
        write = keep & (self.at < self.end)
        for k, v in enumerate(values):
            dr.scatter(self.data, v, self.at * self.width + k, write)
        self.at, self.left = dr.select(keep, self.at + 1, self.at), dr.select(keep, self.left - 1, self.left)

    def finish(self, *others):
        """Runs the kernel, with ``others`` that it computes besides. Returns the rows in torch, [rows, width], or, if there was too
        little space, the number of rows beyond the lanes' own that it takes."""
        dr.scatter(self.rest, I(self.left), self.place, self.place < self.places)
        dr.eval(self.data, self.count, self.rest, *others)
        blocks = int(self.count[0])
        if blocks > self.blocks:
            return blocks * self.more
        rest, n = self.rest.torch(), self.n
        used = lambda size, left: torch.nonzero((torch.arange(size, device=rest.device) < (size - left)[:, None]).view(-1))[:, 0]
        return self.data.torch().view(-1, self.width)[torch.cat((used(OWN, rest[:n]), used(self.more, rest[n:n + blocks]) + OWN * n))]


class KernelLinkRelation(LinkRelation):
    def __init__(self, car, *args, double=False, **settings):
        """As LinkRelation (``tables``: Grids; the footprints, ``ang``, are always kept). double: arithmetic of the
        kernels in double precision."""
        self.F, self.dt = (Float64, torch.float64) if double else (Float32, torch.float32)
        reach = max((float(car.rest_pose(s.shape_id)[:3, 3].abs().max()) for s in car.specs), default=0.) + 4 * float(car.patch_area.max()) ** .5
        # (heights over a plane [m], cosines, places along a segment and size of a blocker in its own frame)
        self.margin = (1e-9, 1e-9, 1e-9, INSIDE) if double else (1e-6 * max(reach, 1.), 1e-6, 2e-6, 1 - 1e-5)
        super().__init__(car, *args, **settings)
        self.angles = True

    # ------------------------------------------------------------------------------------------------ data
    def _tables(self, L):
        return Grids(self.car, L, self.dt)

    def _f(self, x):
        return _data(self.F, x.to(self.dt))

    def _pose(self):
        before = getattr(self, "R", None), getattr(self, "t", None)
        super()._pose()
        T, s = self.tab, self.surf
        self.planes = torch.einsum("pij,pkj->pki", self.R[s], T.plane)
        self.planes[:, 0] += self.t[s]
        self.d_planes = self._f(self.planes)
        if len(T.curved):                                          # of the curved patches those whose surface has moved
            moved = torch.ones(len(self.R), dtype=torch.bool, device=s.device)
            if before[0] is None:
                self.bent = torch.empty_like(T.bent)
            else:
                moved = (self.R != before[0]).flatten(1).any(1) | (self.t != before[1]).any(1)
            on = s[T.curved]
            for k in torch.nonzero(moved[on])[:, 0].split(256):
                x = torch.einsum("pij,pnkj->pnki", self.R[on[k]].to(self.dt), T.bent[k])
                x[:, :, 0] += self.t[on[k]].to(self.dt)[:, None]
                self.bent[k] = x
            self.d_bent = self._f(self.bent)
        if self.inv:
            self.d_binv = self._f(torch.stack(self.inv)[:, :3])
        if hasattr(self, "d_surf"):
            self._t = time.perf_counter()
            return
        dev = self.car.device
        self.d_surf, self.d_area, self.d_flat, self.d_row = _u(s), self._f(self.area), _u(T.flat), _u(T.row)
        self.d_profile = None if T.profile is None else self._f(T.profile)
        self.on_mesh = torch.tensor([sp.kind == "mesh" for sp in self.car.specs], device=dev)[s]
        self.d_on_mesh, self.meshes = _u(self.on_mesh), bool(self.mesh_blocker.any())
        self.d_lobe_s, self.d_lobe_r = (None if v is None else self._f(v) for v in (self.lobe_s, self.lobe_r))
        if self.inv:
            self.d_kind = _u(torch.tensor([KINDS.index(kind) for kind, _ in self.blockers], device=dev))
            self.d_block_surface = _data(I, self.block_surface.to(torch.int32))
        self.S = len(self._at_r[0])
        if self.S > 31:
            raise ValueError("the segments of a link are kept as the bits of a 32-bit number: segments <= 5")
        self.d_W = self._f(torch.stack((*self._at_r, *self._at_s), 1))
        self.d_proj = self._f(self.car.bin_projected.view(self.car.nz, self.car.nphi)[:, 0])
        self._t = time.perf_counter()

    def _covers(self):
        """The covered parts of the patches on the Dr.Jit side: per patch -1 (exposed), -2 (hidden) or the row of its samples."""
        ex = self.exposure
        ex.update()
        row = torch.where(ex._hidden, torch.full_like(ex.row, -2), ex.row)
        self.d_cover = _data(I, torch.nn.functional.pad(row, (0, self.P - len(row)), value=-1).to(torch.int32))
        self.d_exposed = _data(I, ex.e.to(torch.int32)) if len(ex.e) else dr.opaque(I, 0)

    def _points(self, p, l, i, j, frame=False):
        """As LinkRelation._points, from the kernels' tables."""
        T, h = self.tab, torch.pow(torch.tensor(.5, dtype=DT, device=p.device), l.to(DT))
        w = self.planes[p]
        x = w[:, 0] + ((i.to(DT) + .5) * h)[:, None] * w[:, 1] + ((j.to(DT) + .5) * h)[:, None] * w[:, 2]
        n, t = w[:, 3].clone(), w[:, 4].clone()
        k = torch.nonzero(~T.flat[p])[:, 0]
        if len(k):
            m = 1 << T.L
            step = 1 << (T.L - l[k])
            inner = (i[k] * step + step // 2) * (m + 1) + j[k] * step + step // 2
            at = torch.where(l[k] < T.L, inner, (m + 1) ** 2 + i[k] * m + j[k])
            b = self.bent[T.row[p[k]], at].to(DT)
            x[k], n[k], t[k] = b[:, 0], b[:, 1], b[:, 2]
        return (x, n, t, torch.linalg.cross(n, t)) if frame else (x, n)

    # ------------------------------------------------------------------------------------------------ elements in a kernel
    def _patch(self, p, active=True):
        q, F = _Patch(), self.F
        g = lambda k: dr.gather(F, self.d_planes, p * 15 + k, active)
        q.o, q.e1, q.e2, q.n, q.t = ([g(3 * r + c) for c in range(3)] for r in range(5))
        q.p, q.surface, q.area = p, dr.gather(U, self.d_surf, p, active), dr.gather(F, self.d_area, p, active)
        q.flat = dr.neq(dr.gather(U, self.d_flat, p, active), 0)
        q.first = dr.gather(U, self.d_row, p, active) * self.tab.points
        q.cover = dr.gather(I, self.d_cover, p, active) if self.exposure is not None else None
        return q

    def _bent(self, q, k, c, active):
        """Three numbers from column c on of the point k of a curved patch's table (absolute row)."""
        return [dr.gather(self.F, self.d_bent, k * 9 + c + a, active) for a in range(3)]

    def _element(self, q, l, i, j, active=True, centre=False):
        """The element's corner, its edges a and b, their twist (corner 11 = o + a + b + twist), centre, normal and tangent.
        centre: only the last three are asked for."""
        F, L = self.F, self.tab.L
        h = F(U(1) << (L - l)) * .5 ** L
        a, b = [h * v for v in q.e1], [h * v for v in q.e2]
        o = [q.o[k] + F(i) * a[k] + F(j) * b[k] for k in range(3)]
        x = [o[k] + .5 * (a[k] + b[k]) for k in range(3)]
        n, t, twist = q.n, q.t, [F(0)] * 3
        if len(self.tab.curved):
            N, on = (1 << L) + 1, active & ~q.flat
            step = U(1) << (L - l)
            at = q.first + (i * step) * N + j * step
            mid = dr.select(l < L, at + (step >> 1) * (N + 1), q.first + N * N + (i << L) + j)
            if not centre:
                corner = lambda k: self._bent(q, k, 0, on)
                c00, c01, c10, c11 = corner(at), corner(at + step), corner(at + step * N), corner(at + step * (N + 1))
                o, a, b = choose(q.flat, o, c00), choose(q.flat, a, sub(c10, c00)), choose(q.flat, b, sub(c01, c00))
                twist = choose(q.flat, twist, [c11[k] - c10[k] - c01[k] + c00[k] for k in range(3)])
            x, n, t = choose(q.flat, x, self._bent(q, mid, 0, on)), choose(q.flat, n, self._bent(q, mid, 3, on)), choose(q.flat, t, self._bent(q, mid, 6, on))
        return o, a, b, twist, x, n, t

    def _share(self, q, l, i, active=True):
        """The element's share of its patch's area (Elements.share)."""
        F, L = self.F, self.tab.L
        h = F(U(1) << (L - l)) * .5 ** L
        if self.d_profile is None:
            return h * h
        return h * dr.gather(F, self.d_profile, q.p * ((2 << L) - 1) + (U(1) << l) - 1 + i, active)

    def _bulge(self, q, e):
        """How far a point of the element can lie outside the hull of its corners: nothing on a plane; twice the way from the
        centre to the corners' mean on a sphere (about the sagitta); on a mesh, whose surface between the corners is not
        known here, the reach of the element around its centre."""
        F = self.F
        if not len(self.tab.curved):
            return F(0)
        o, a, b, twist, x = e[:5]
        mean = [o[k] + .5 * (a[k] + b[k]) + .25 * twist[k] - x[k] for k in range(3)]
        out = 2 * norm(mean)
        if bool(self.on_mesh.any()):
            far = F(0)
            for c in (o, [o[k] + a[k] for k in range(3)], [o[k] + b[k] for k in range(3)], [o[k] + a[k] + b[k] + twist[k] for k in range(3)]):
                far = dr.maximum(far, norm(sub(c, x)))
            out = dr.select(dr.neq(dr.gather(U, self.d_on_mesh, q.p), 0), far, out)
        return dr.select(q.flat, F(0), out)

    # ------------------------------------------------------------------------------------------------ blockers in a kernel
    def _in_frame(self, m, e):
        """An element's corner, edges and twist in the frame of a blocker (m: its world-to-unit matrix)."""
        turn = lambda v: [m[4 * a] * v[0] + m[4 * a + 1] * v[1] + m[4 * a + 2] * v[2] for a in range(3)]
        o = turn(e[0])
        return [o[a] + m[4 * a + 3] for a in range(3)], turn(e[1]), turn(e[2]), turn(e[3])

    def _apart(self, m, kind, ends, bulges):
        """Whether one of the blocker's face planes lies between it and the two elements: no segment meets it then."""
        out = False
        for a in range(3):
            size = dr.sqrt(m[4 * a] * m[4 * a] + m[4 * a + 1] * m[4 * a + 1] + m[4 * a + 2] * m[4 * a + 2])
            half = dr.select(dr.eq(kind, KINDS.index("rect")), self.F(0), self.F(1)) if a == 2 else 1.
            low, high = [], []
            for (o, u, v, w), bulge in zip(ends, bulges):
                k = [o[a], o[a] + u[a], o[a] + v[a], o[a] + u[a] + v[a] + w[a]]
                low.append(dr.minimum(dr.minimum(k[0], k[1]), dr.minimum(k[2], k[3])) - bulge * size)
                high.append(dr.maximum(dr.maximum(k[0], k[1]), dr.maximum(k[2], k[3])) + bulge * size)
            out |= (dr.minimum(low[0], low[1]) >= half) | (dr.maximum(high[0], high[1]) <= -half)
        return out

    def _segments(self, name, kind, ends, active):
        """The segments of a link that an analytic blocker meets (links.segment_hits), as a bit mask; ends: the two elements
        in the blocker's frame."""
        F, (_, _, small, inside) = self.F, self.margin
        (ro, ra, rb, rw), (so, sa, sb, sw) = ends
        q, out = U(0), I(0)
        loop = Loop(name, lambda: (q, out))
        while loop(active & (q < self.S)):
            fu, fv, gu, gv = (dr.gather(F, self.d_W, q * 4 + k) for k in range(4))
            x = [ro[a] + fu * ra[a] + fv * rb[a] + fu * fv * rw[a] for a in range(3)]
            d = [so[a] + gu * sa[a] + gv * sb[a] + gu * gv * sw[a] - x[a] for a in range(3)]
            s = dr.clamp(-dot(x, d) / dr.maximum(dot(d, d), 1e-30), 0., 1.)
            c = [x[a] + s * d[a] for a in range(3)]
            sphere = dot(c, c) < inside
            safe = [dr.select(dr.abs(v) < 1e-30, F(1e-30), v) for v in d]
            s = -x[2] / safe[2]
            rect = (s > small) & (s < 1 - small) & (dr.abs(x[0] + s * d[0]) <= inside) & (dr.abs(x[1] + s * d[1]) <= inside)
            near, far = F(-math.inf), F(math.inf)
            for a in range(3):
                lo, hi = (-inside - x[a]) / safe[a], (inside - x[a]) / safe[a]
                near, far = dr.maximum(near, dr.minimum(lo, hi)), dr.minimum(far, dr.maximum(lo, hi))
            box = (near < far - small) & (far > small) & (near < 1 - small)
            hit = dr.select(dr.eq(kind, 0), sphere, dr.select(dr.eq(kind, 1), box, rect))
            out |= dr.select(hit, I(1) << I(q), I(0))
            q += 1
        return out

    def _blocked(self, r, s, er, es, at_r, at_s, active):
        """The segments of a link that do not pass, as a bit mask: those that start or end on a covered point, and those that
        meet a blocker other than the two surfaces themselves. at_r, at_s: (level, i, j) of the elements."""
        F, out = self.F, I(0)
        if self.exposure is not None:
            G = self.exposure.grid
            q = U(0)
            touched = active & (dr.neq(r.cover, -1) | dr.neq(s.cover, -1))

            def covered(end, at, fu, fv):
                h = F(U(1) << (self.tab.L - at[0])) * (.5 ** self.tab.L * G)
                iu, iv = (dr.minimum(U((F(k) + f) * h), G - 1) for k, f in ((at[1], fu), (at[2], fv)))
                on = touched & (end.cover >= 0)
                seen = dr.gather(I, self.d_exposed, (U(end.cover) * G + iu) * G + iv, on)
                return dr.eq(end.cover, -2) | (on & dr.eq(seen, 0))

            loop = Loop("covers", lambda: (q, out))
            while loop(touched & (q < self.S)):
                fu, fv, gu, gv = (dr.gather(F, self.d_W, q * 4 + k) for k in range(4))
                out |= dr.select(covered(r, at_r, fu, fv) | covered(s, at_s, gu, gv), I(1) << I(q), I(0))
                q += 1
        if not self.inv:
            return out
        every = (1 << self.S) - 1
        bulges = self._bulge(r, er), self._bulge(s, es)
        b, seen = U(0), I(0)                                       # seen: the link comes near a mesh
        loop = Loop("blockers", lambda: (b, out, seen))
        while loop(active & (b < len(self.blockers)) & dr.neq(out, every)):
            m = [dr.gather(F, self.d_binv, b * 12 + k) for k in range(12)]
            kind, surface = dr.gather(U, self.d_kind, b), dr.gather(I, self.d_block_surface, b)
            ends = self._in_frame(m, er), self._in_frame(m, es)
            near = ~self._apart(m, kind, ends, bulges)
            mesh = dr.eq(kind, KINDS.index("mesh"))
            own = dr.eq(surface, I(r.surface)) | dr.eq(surface, I(s.surface))    # convex or flat: it hides none of its own links
            out |= self._segments("segments", kind, ends, near & ~own & ~mesh)
            seen |= dr.select(near & mesh, I(1), I(0))
            b += 1
        if self.meshes and self.occluder is not None:
            out |= self._mesh_segments(r, s, er, es, active & dr.neq(seen, 0) & dr.neq(out, every))
        return out

    def _mesh_segments(self, r, s, er, es, active):
        """The segments that meet a mesh, by the scene's test. The flat cell of a curved end element is not on the surface,
        so the part of the segment within the element's reach of that end is left out."""
        F = self.F

        def reach(end, e):
            o, a, b, w = e[:4]
            c = [.5 * (a[k] + b[k]) + .25 * w[k] for k in range(3)]                  # from corner 00 to the corners' mean
            far = F(0)
            for v in ([F(0)] * 3, a, b, [a[k] + b[k] + w[k] for k in range(3)]):
                far = dr.maximum(far, norm(sub(v, c)))
            return dr.select(end.flat, F(0), far)

        near_r, near_s = reach(r, er), reach(s, es)
        (ro, ra, rb, rw), (so, sa, sb, sw) = er[:4], es[:4]
        q, out = U(0), I(0)
        loop = Loop("mesh segments", lambda: (q, out))
        while loop(active & (q < self.S)):
            fu, fv, gu, gv = (dr.gather(F, self.d_W, q * 4 + k) for k in range(4))
            x = [ro[a] + fu * ra[a] + fv * rb[a] + fu * fv * rw[a] for a in range(3)]
            d = [so[a] + gu * sa[a] + gv * sb[a] + gu * gv * sw[a] - x[a] for a in range(3)]
            length = norm(d)
            way = [d[a] / dr.maximum(length, 1e-30) for a in range(3)]
            t0 = dr.minimum(near_r, .45 * length) + 1e-4
            t1 = length - dr.minimum(near_s, .45 * length) - 1e-4
            hit = self.occluder([x[a] + t0 * way[a] for a in range(3)], way, t1 - t0, active & (t1 > t0))
            out |= dr.select(hit, I(1) << I(q), I(0))
            q += 1
        return out

    # ------------------------------------------------------------------------------------------------ the terms of a link
    def _polygon(self, n, V):
        """links.polygon_projected for one point: normal n and the four vertices V (cyclic, relative to the point)."""
        F, tol = self.F, self.margin[0]
        h = [dot(v, n) for v in V]

        def term(a, b):
            c = cross(a, b)
            s = norm(c)
            return dot(c, n) * dr.atan2(s, dot(a, b)) / dr.maximum(s, 1e-30)

        total, E, N, leaves, enters = F(0), [F(0)] * 3, [F(0)] * 3, False, False
        for k in range(4):
            a, b, ha, hb = V[k], V[(k + 1) % 4], h[k], h[(k + 1) % 4]
            up, upn = ha > -tol, hb > -tol
            den = ha - hb
            t = dr.clamp(ha / dr.select(dr.abs(den) < 1e-30, F(1), den), 0., 1.)
            X = [a[q] + t * (b[q] - a[q]) for q in range(3)]                          # where the edge crosses the horizon
            total += dr.select(up | upn, term(choose(up, a, X), choose(upn, b, X)), 0.)
            leave, enter = up & ~upn, ~up & upn
            E, N = choose(leave, X, E), choose(enter, X, N)
            leaves, enters = leaves | leave, enters | enter
        total += dr.select(leaves & enters, term(E, N), 0.)
        return dr.abs(total) * .5

    def _solid_angle(self, er, s, es, at_s, active):
        """Projected solid angle of the sender element at the receiver's centre. A curved element is taken as its chart cells
        at level ``curve``, flat quadrilaterals, each one counted where it faces the point and scaled to the area of the
        surface it stands for."""
        F, L, x, n = self.F, self.tab.L, er[4], er[5]
        o, a, b, w = es[:4]
        base = sub(o, x)
        plain = [base, [base[k] + a[k] for k in range(3)], [base[k] + a[k] + b[k] + w[k] for k in range(3)], [base[k] + b[k] for k in range(3)]]
        if not len(self.tab.curved):
            return self._polygon(n, plain)
        l, i, j = at_s
        shift = dr.select(s.flat | (l >= self.curve), U(0), self.curve - l)
        N, step = (1 << L) + 1, U(1) << (L - l - shift)
        k, total = U(0), F(0)
        loop = Loop("cells", lambda: (k, total))
        while loop(active & (k < U(1) << (shift + shift))):
            ci, cj = (i << shift) + (k >> shift), (j << shift) + (k & ((U(1) << shift) - 1))
            at = s.first + (ci * step) * N + cj * step
            corner = lambda c: sub(self._bent(s, c, 0, ~s.flat), x)
            V = [choose(s.flat, p, c) for p, c in zip(plain, (corner(at), corner(at + step * N), corner(at + step * (N + 1)), corner(at + step)))]
            value = self._polygon(n, V)
            nq = cross(sub(V[2], V[0]), sub(V[3], V[1]))
            area = .5 * norm(nq)
            flip = dr.select(dot(nq, es[5]) < 0, F(-1), F(1))
            mean = [V[0][q] + V[1][q] + V[2][q] + V[3][q] for q in range(3)]
            cell = s.area * self._share(s, l + shift, ci)
            total += dr.select(s.flat, value, dr.select(dot(mean, nq) * flip < 0, value * cell / dr.maximum(area, 1e-30), 0.))
            k += 1
        return total

    def _write(self, r, s, er, es, at_r, at_s, visible, active, leaf, rows):
        """The entries of a link: the closed-form term over the direction bins of the footprint, a box of the element's solid angle
        around its direction in the (cos, azimuth) plane (links.LinkRelation._emit)."""
        F, nz, nphi, NB = self.F, self.car.nz, self.car.nphi, self.NB
        exact = self._solid_angle(er, s, es, at_s, active)
        x, nx, tx, y, ny, ty = er[4], er[5], er[6], es[4], es[5], es[6]
        bx, by = cross(nx, tx), cross(ny, ty)
        area = s.area * self._share(s, at_s[0], at_s[1])
        d = sub(y, x)
        r2 = dot(d, d)
        inv = 1 / dr.maximum(dr.sqrt(r2), 1e-30)
        way = [d[k] * inv for k in range(3)]
        cy = -dot(way, ny)
        omega = dr.maximum(cy, .05) * area / (r2 + area / math.pi)
        G = exact * visible * self._share(r, at_r[0], at_r[1])
        active = active & (exact > 1e-12) & (G > 0)
        # the direction's place in the sender's bin (carrier.direction_coords of the direction away from the sender)
        zs = dr.clamp(cy, 0., 1.)
        ps = (dr.atan2(-dot(way, by), -dot(way, ty)) + math.pi) / (2 * math.pi) * nphi
        ring, sector = dr.clamp(dr.floor(zs * nz), 0., nz - 1.), dr.clamp(dr.floor(ps), 0., nphi - 1.)
        low, high = ring / nz, (ring + 1) / nz
        zzs, pps = dr.clamp((zs * zs - low * low) / (high * high - low * low), 0., 1.), dr.clamp(ps - sector, 0., 1.)
        col = I(s.p * NB) + I(ring) * nphi + I(sector)
        # the footprint and the rings and sectors that it reaches
        z = dr.clamp(dot(way, nx), 0., 1.)
        phf = (dr.atan2(dot(way, bx), dot(way, tx)) + math.pi) / (2 * math.pi)
        sin = dr.maximum(dr.sqrt(dr.maximum(1 - z * z, 0.)), .05)
        ap = dr.minimum(dr.sqrt(omega) / 2 / sin / (2 * math.pi), ap_max(nphi))
        az = omega / (4 * ap * 2 * math.pi)
        lo, hi = dr.clamp(z - az, 0., 1.), dr.clamp(z + az, 0., 1.)
        whole = hi * hi - lo * lo
        rings = [dr.clamp(dr.floor(v * nz), 0., nz - 1.) for v in (lo, hi)]
        c, turn, last = rings[0] + 0, dr.floor((phf - ap) * nphi), dr.floor((phf + ap) * nphi)
        code = lambda at: I((at[0] << 16) | (at[1] << 8) | at[2])
        names = col, code(at_r), code(at_s), I(leaf)
        rows.room(active, U((rings[1] - rings[0] + 1) * (last - turn + 1)))
        loop = Loop("rows", lambda: (c, turn, *rows.state()))
        while loop(active & (turn <= last)):
            z0, z1 = c / nz, (c + 1) / nz
            zlo, zhi = dr.maximum(lo, z0), dr.minimum(hi, z1)
            measure = z1 * z1 - z0 * z0
            part = dr.maximum(zhi * zhi - zlo * zlo, 0.) * dr.select(zhi > zlo, F(1), F(0))
            fz = dr.select(whole > 0, part / dr.select(whole > 0, whole, F(1)), 1.)      # no height: the direction's own ring
            e0 = turn / nphi
            plo, phi = dr.maximum(phf - ap, e0), dr.minimum(phf + ap, e0 + 1 / nphi)
            f = fz * (dr.maximum(phi - plo, 0.) / (2 * ap))
            row = I(r.p * NB) + I(c) * nphi + I(turn - dr.floor(turn / nphi) * nphi)
            shape = (G * f / dr.gather(F, self.d_proj, U(c)), dr.clamp(((zhi * zhi + zlo * zlo) / 2 - z0 * z0) / measure, 0., 1.),
                     dr.maximum((zhi * zhi - zlo * zlo) / measure / 2, 0.), dr.clamp(((plo + phi) / 2 - e0) * nphi, 0., 1.),
                     dr.maximum((phi - plo) * nphi / 2, 0.), zzs, pps)
            rows.add(f > 1e-6, (row, *names, *(dr.reinterpret_array_v(I, Float32(v)) for v in shape)))
            done = c >= rings[1]
            turn = dr.select(done, turn + 1, turn)
            c = dr.select(done, rings[0], c + 1)

    # ------------------------------------------------------------------------------------------------ the kernels
    def _limit(self, r, s):
        """The solid angle, seen from the receiver, up to which a sender element is fine enough."""
        F = self.F
        limit = F(self.eps * self.obin)
        if self.lobe_s is not None:
            limit *= dr.gather(F, self.d_lobe_s, s.surface)
        if self.lobe_r is not None:
            limit = dr.minimum(limit, self.eps * self.obin * dr.gather(F, self.d_lobe_r, r.surface))
        return limit

    def _choice(self, r, s, x, y, at_r, at_s, limit, ask):
        """What becomes of a pair for its geometry (links.LinkRelation._decide); x, y: centre and normal of the elements. Returns: it is a
        leaf, the receiver is split, the sender is split; the solid angles of the receiver and of the sender from the other one."""
        F, (flat_tol, cos_tol, _, _) = self.F, self.margin
        ar, as_ = r.area * self._share(r, at_r[0], at_r[1]), s.area * self._share(s, at_s[0], at_s[1])
        d = sub(y[0], x[0])
        r2 = dot(d, d)
        rise, fall = dot(d, x[1]), -dot(d, y[1])
        slope = norm(cross(x[1], y[1]))
        behind = r.flat & s.flat & ((rise + dr.sqrt(as_) * slope <= flat_tol) | (fall + dr.sqrt(ar) * slope <= flat_tol))
        size_s, size_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        need_s = ((size_s > limit) | (at_s[0] < self.min_level)) & (at_s[0] < self.max_level)
        need_r = (size_r > self.eps_r * self.obin) & (at_r[0] < self.max_r)
        ask = ask & ~behind
        split_s = ask & need_s & ((size_s >= size_r) | ~need_r)
        split_r = ask & need_r & ~split_s
        leaf = ask & ~split_s & ~split_r & ((fall > cos_tol * dr.sqrt(r2)) | ~s.flat)
        return leaf, split_r, split_s, size_r, size_s

    def _k_tree(self, receiver, sender, space):
        """Root links (packed addresses) -> their geometry leaves, rows of two packed addresses (_Rows.finish)."""
        F, n = self.F, len(receiver)
        (rp, *at_r), (sp, *at_s) = unpack(_u(receiver)), unpack(_u(sender))
        r, s = self._patch(rp), self._patch(sp)
        limit, walk, rows, active = self._limit(r, s), _Walk(at_r, at_s), _Rows(2, n, space, 64), dr.full(dr.mask_t(F), True, n)
        with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):            # also where a scene's own code has switched it off
            loop = Loop("tree", lambda: (*walk.state(), *rows.state(), active))
            while loop(active):
                x, y = self._element(r, *walk.r, active, centre=True)[4:6], self._element(s, *walk.s, active, centre=True)[4:6]
                leaf, split_r, split_s, _, _ = self._choice(r, s, x, y, walk.r, walk.s, limit, active)
                rows.room(leaf, 1)
                rows.add(leaf, (I(pack(rp, *walk.r)), I(pack(sp, *walk.s))))
                active = active & walk.step(split_r, split_s)
        return rows.finish(),

    def _k_see(self, receiver, sender, leaf, space):
        """Geometry leaves (packed addresses) and their numbers -> their entries, rows of COLUMNS (_Rows.finish), and whether each of them
        was split for its visibility."""
        F, n = self.F, len(receiver)
        (rp, *at_r), (sp, *at_s) = unpack(_u(receiver)), unpack(_u(sender))
        r, s, leaf = self._patch(rp), self._patch(sp), _u(leaf)
        limit, walk, rows, active = self._limit(r, s), _Walk(at_r, at_s), _Rows(WIDTH, n, space, self.NB), dr.full(dr.mask_t(F), True, n)
        deep_s, deep_r, cut = U(self.vis_level), U(self.vis_level), I(0)
        if self.cover_level:
            deep_r = dr.select(dr.neq(r.cover, -1), deep_r + self.cover_level, deep_r)
        with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
            loop = Loop("see", lambda: (*walk.state(), *rows.state(), cut, active))
            while loop(active):
                at_r, at_s = walk.r, walk.s
                er, es = self._element(r, *at_r, active), self._element(s, *at_s, active)
                start = active & dr.eq(walk.depth, 0)
                seen, split_r, split_s, size_r, size_s = self._choice(r, s, er[4:6], es[4:6], at_r, at_s, limit, active & ~start)
                seen = seen | start
                open_ = I(self.S) - I(dr.popcnt(U(self._blocked(r, s, er, es, at_r, at_s, seen))))
                part = seen & (open_ > 0) & (open_ < self.S)
                can_s, can_r = at_s[0] < deep_s, at_r[0] < deep_r
                view_s = part & can_s & ((size_s >= size_r) | ~can_r)
                view_r = part & can_r & ~view_s
                cut = dr.select(start & (view_s | view_r), I(1), cut)
                self._write(r, s, er, es, at_r, at_s, F(open_) / self.S, seen & ~view_s & ~view_r & (open_ > 0), leaf, rows)
                active = active & walk.step(split_r | view_r, split_s | view_s)
        return rows.finish(cut), cut

    def _k_find(self, moved, cover, blockers, before):
        """What an edit asks of every leaf: 0 nothing, 1 to be evaluated again, 2 to be dropped, 3 an empty row. moved: [surfaces]
        bool; cover: [NP] bool, patches with another covered part; blockers: the numbers of the moved blockers; before:
        their world-to-unit matrices before the edit."""
        F, K = self.F, len(blockers)
        n = self.rows
        code = _data(I, self.codes[:n])
        lane = dr.arange(U, n)
        a, b = U(dr.gather(I, code, lane * 2)), U(dr.gather(I, code, lane * 2 + 1))
        full = dr.neq(a, U(0xffffffff))
        (rp, rl, ri, rj), (sp, sl, si, sj) = unpack(a), unpack(b)
        d_moved, d_cover = _u(moved), _u(cover)
        surface = lambda p: dr.gather(U, self.d_surf, p, full)
        gone = full & (dr.neq(dr.gather(U, d_moved, surface(rp), full), 0) | dr.neq(dr.gather(U, d_moved, surface(sp), full), 0))
        again = full & ~gone & (dr.neq(dr.gather(U, d_cover, rp, full), 0) | dr.neq(dr.gather(U, d_cover, sp, full), 0))
        if K:
            ask = full & ~gone & ~again
            pose = self._f(torch.stack([m for old, k in zip(before, blockers) for m in (old, self.inv[k])])[:, :3])        # old, new, ..
            kinds = _u(torch.tensor([KINDS.index(self.blockers[k][0]) for k in blockers], device=self.car.device))
            r, s = self._patch(rp, ask), self._patch(sp, ask)
            er, es = self._element(r, rl, ri, rj, ask), self._element(s, sl, si, sj, ask)
            bulges = self._bulge(r, er), self._bulge(s, es)
            split = dr.neq(b & SPLIT, 0)
            k, held, hit = U(0), I(0), dr.full(dr.mask_t(F), False, n)
            with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
                loop = Loop("moved blockers", lambda: (k, held, hit))
                while loop(ask & ~hit & (k < 2 * K)):
                    m = [dr.gather(F, pose, k * 12 + c) for c in range(12)]
                    kind = dr.gather(U, kinds, k >> 1)
                    ends = self._in_frame(m, er), self._in_frame(m, es)
                    near = ~self._apart(m, kind, ends, bulges)
                    whole = split | dr.eq(kind, KINDS.index("mesh"))
                    bits = self._segments("moved segments", kind, ends, near & ~whole)
                    second = dr.neq(k & 1, 0)
                    hit = hit | (near & whole) | (second & dr.neq(bits, held))
                    held = bits
                    k += 1
            again = again | hit
        out = dr.select(~full, I(3), dr.select(gone, I(2), dr.select(again, I(1), I(0))))
        dr.eval(out)
        return out.torch()

    # ------------------------------------------------------------------------------------------------ build and update
    def _roots(self, moved):
        """The root links of the pairs of patches of which one is on a surface of the mask ``moved``: packed addresses of the
        receiver and sender elements."""
        on = moved[self.surf]
        pairs = on[:, None] | on[None]
        pairs.fill_diagonal_(False)
        for side, patches in ((0, self.received), (1, self.sent)):
            if patches is not None:
                pairs &= patches[:, None] if side == 0 else patches[None]
        rp, sp = torch.nonzero(pairs, as_tuple=True)
        n = 1 << self.r0
        i, j = (k.reshape(-1).repeat(len(rp)) for k in torch.meshgrid(*(torch.arange(n, device=rp.device),) * 2, indexing="ij"))
        return pack(rp.repeat_interleave(n * n), self.r0, i, j), pack(sp.repeat_interleave(n * n), 0, 0, 0)

    def _launch(self, kernel, links, expect):
        """A kernel on start links (tensors of one length, at least one), in parts that bound its memory. expect: how many rows they
        are likely to make; with too little space a part is launched again. Returns what the kernel returns, of all parts, in torch."""
        n, out = len(links[0]), []
        for part in zip(*(v.split(1 << 21) for v in links)):
            space = expect * len(part[0]) / n + 2 * len(part[0])     # beyond the lanes' own rows
            while True:
                made, *others = kernel(*part, space)
                if torch.is_tensor(made):
                    break
                space = made
            out.append((made, *(v.torch() for v in others)))
        return out[0] if len(out) == 1 else tuple(torch.cat(v) for v in zip(*out))

    def _leaves(self, roots, expect):
        """The geometry leaves [n, 2] of the root links (packed addresses)."""
        if not len(roots[0]):                                    # an edit that moves a light alone, a scene without a pair of surfaces
            return torch.empty((0, 2), dtype=torch.int32, device=self.car.device)
        return self._launch(self._k_tree, roots, expect)[0]

    def _entries(self, leaves, expect):
        """The entries of the leaves with these numbers, [n, WIDTH]. Marks which of them are split for their visibility."""
        if not len(leaves):
            return torch.empty((0, WIDTH), dtype=torch.int32, device=self.car.device)
        code = self.codes[leaves]
        sender = code[:, 1] & (SPLIT - 1)
        rows, cut = self._launch(self._k_see, (code[:, 0], sender, leaves), expect)
        self.codes[leaves, 1] = sender | torch.where(cut != 0, -SPLIT, 0).to(torch.int32)
        return rows

    def _build(self, senders, receivers, r0):
        dev = self.car.device
        self.sent, self.received = (None if names is None else torch.isin(self.surf, torch.tensor([self.car.index[n] for n in names], device=dev))
                                    for names in (senders, receivers))
        if self.exposure is not None:
            self._covers()
        r, s = self._roots(torch.ones(len(self.car.specs), dtype=torch.bool, device=dev))
        leaves = self._leaves((r, s), len(r))
        self.rows = len(leaves)
        self.codes = self._room(self.rows, 2, leaves)
        self._clock("tree")
        rows = self._entries(torch.arange(self.rows, device=dev), 3 * self.rows)
        self.count = len(rows)
        self.data = self._room(self.count, WIDTH, rows)
        self._clock("entries")
        self._finish()
        self._clock("index")
        self.stats = dict(roots=len(r), leaves=self.rows, entries=self.count)

    def _room(self, size, width, old=None):
        """An array with room for ``size`` rows and some more; it starts with the rows of ``old``."""
        out = torch.empty((size + size // 8 + 1024, width), dtype=torch.int32, device=self.car.device)
        if old is not None:
            out[:len(old)] = old
        return out

    def update(self):
        """Bring the relation to the carrier's current poses. Returns counts of what was rebuilt, re-evaluated, kept."""
        t0 = time.perf_counter()
        self.times, dev = {}, self.car.device
        cover = torch.zeros(self.P, dtype=torch.bool, device=dev)                        # patches with another cover
        if self.exposure is not None:
            self._covers()
            changed = self.exposure.changed(self._cover)
            cover[:len(changed)] = changed
            self._cover = self.exposure.state()
        R0, T0, inv0 = self.R, self.t, self.inv
        self._pose()
        moved = (self.R != R0).flatten(1).any(1) | (self.t != T0).any(1)                 # per surface
        blockers = [k for k, change in enumerate(torch.stack(self.inv).ne(torch.stack(inv0)).flatten(1).any(1).tolist()) if change] if self.inv else []
        live = self.stats["leaves"]
        if not blockers and not bool(moved.any() | cover.any()):                         # the entries hold as they are
            return dict(moved_surfaces=0, leaves=live, leaves_rebuilt=0, leaves_reevaluated=0, leaves_kept=live,
                        entries=self.count, entries_kept=self.count, entries_new=0)
        self._clock("pose")
        state = self._k_find(moved, cover, blockers, [inv0[k] for k in blockers]) if self.rows else torch.empty(0, dtype=torch.int32, device=dev)
        again = torch.nonzero(state == 1)[:, 0]
        free = torch.nonzero(state >= 2)[:, 0]                                           # rows that new leaves can take
        gone = int((state == 2).sum())
        lost = torch.nonzero((state != 0)[self.data[:self.count, 4]])[:, 0]              # rows of the entries that go
        self._clock("find")
        # leaves: the numbers of those that stay do not change; new ones take free rows first
        fresh = self._leaves(self._roots(moved), 1.25 * gone)
        place = free[:len(fresh)]
        self.codes[free] = -1
        if len(fresh) > len(free):
            more = self.rows + len(fresh) - len(free)
            if more > len(self.codes):
                self.codes = self._room(more, 2, self.codes[:self.rows])
            place = torch.cat((free, torch.arange(self.rows, more, device=dev)))
            self.rows = more
        self.codes[place] = fresh
        self._clock("tree")
        split = self.codes[again, 1] < 0                                                 # lanes of one kind side by side
        rows = self._entries(torch.cat((again[split], again[~split], place)), 1.25 * len(lost))
        self._clock("entries")
        # entries: new ones take the rows of those that go; what is left of these is filled from the end
        kept, n = self.count - len(lost), len(rows)
        more = kept + n
        if n >= len(lost):
            if more > len(self.data):
                self.data = self._room(more, WIDTH, self.data[:self.count])
            self.data[torch.cat((lost, torch.arange(self.count, more, device=dev)))] = rows
        else:
            self.data[lost[:n]] = rows
            rest = lost[n:]
            tail = torch.ones(self.count - more, dtype=torch.bool, device=dev)
            tail[rest[rest >= more] - more] = False
            self.data[rest[rest < more]] = self.data[torch.nonzero(tail)[:, 0] + more]
        self.count = more
        self._finish()
        self._clock("index")
        self.seconds = time.perf_counter() - t0
        leaves = live - gone + len(fresh)
        self.stats = dict(self.stats, leaves=leaves, entries=self.count)
        return dict(moved_surfaces=int(moved.sum()), leaves=leaves, leaves_rebuilt=len(fresh), leaves_reevaluated=len(again),
                    leaves_kept=live - gone - len(again), entries=self.count, entries_kept=kept, entries_new=n)

    def _finish(self):
        """Number the state of the entries (``version``) and make their views; with ``ordered`` they are sorted by receiver patch
        (gather_full reads ranges of patches)."""
        self.version = getattr(self, "version", 0) + 1
        self.first = None
        if self.ordered:
            patch = torch.div(self.data[:self.count, 0], self.NB, rounding_mode="floor")
            self.data[:self.count] = self.data[torch.argsort(patch, stable=True)]
            patch = torch.div(self.data[:self.count, 0], self.NB, rounding_mode="floor").contiguous()
            self.first = torch.searchsorted(patch, torch.arange(self.P + 1, dtype=torch.int32, device=patch.device))
        whole = self.data[:self.count]
        self.row, self.col, self.cell, self.sender, self.owner = (whole[:, k] for k in range(5))
        real = whole.view(torch.float32)
        self.coef, self.ang = real[:, 5], real[:, 6:12]
        self._hats = {}

    # ------------------------------------------------------------------------------------------------ what follows from the entries
    def _derived(self, name, make):
        if name not in self._hats:
            self._hats[name] = make()
        return self._hats[name]

    def _corner_weights(self, code):
        """[entries, 4]: the weights of an element's centre on the four corners of its patch."""
        h = torch.pow(torch.tensor(.5, device=code.device), (code >> 16).float())
        u, v = (((code >> 8) & 255).float() + .5) * h, ((code & 255).float() + .5) * h
        return torch.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), 1)

    @property
    def wx(self):
        return self._derived("wx", lambda: self._corner_weights(self.cell))

    @property
    def wy(self):
        return self._derived("wy", lambda: self._corner_weights(self.sender))

    @property
    def wa(self):
        def make():
            z, p = self.ang[:, 0], self.ang[:, 2]
            return torch.stack(((1 - z) * (1 - p), (1 - z) * p, z * (1 - p), z * p), 1)
        return self._derived("wa", make)

    @property
    def leaf(self):
        """[8, leaves]: receiver and sender element of every geometry leaf (patch, level, i, j each)."""
        c = self.codes[:self.rows].long()
        c = c[c[:, 0] >= 0]
        return torch.stack((*unpack(c[:, 0]), *unpack(c[:, 1])))

    @property
    def ent(self):
        """The entries by name, as LinkRelation holds them, and their ``key``: the link and the receiver bin."""
        out = {k: getattr(self, k) for k in ("row", "col", "coef", "cell", "sender", "ang", "wx", "wy", "wa")}
        key = torch.div(self.row, self.NB, rounding_mode="floor").long()
        for v, bits in ((self.cell >> 16, 3), ((self.cell >> 8) & 255, 7), (self.cell & 255, 7), (torch.div(self.col, self.NB, rounding_mode="floor"), 12),
                        (self.sender >> 16, 3), ((self.sender >> 8) & 255, 7), (self.sender & 255, 7)):
            key = (key << bits) | v.long()
        return dict(out, key=(key << 6) | (self.row % self.NB).long())
