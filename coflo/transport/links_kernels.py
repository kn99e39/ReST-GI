"""The link relation of ``coflo.transport.links`` in kernels.

The relation, its rules and its selective update are those of ``LinkRelation``, which stays the reference (the tests compare the
two entry by entry, in double precision). There every round of splitting is some dozens of tensor operations over all links.
On a current GPU the arithmetic of a million links takes a fraction of a millisecond in single precision; what costs time
is the way there. The kernels (links_kernels.cu, coflo.physical.cuda_kernel) are:

  tree       root links, of all patches (a build from nothing) or of moved ones -> geometry leaves. This takes the two elements
             only. A lane follows a root link down its tree of splits, depth first (Walk). Where two patches touch the tree has
             more than a thousand leaves
  see        geometry leaves, new ones and those that have to be evaluated again -> entries. A launch is one round: it tests the
             segments of every pair against the blockers, and writes the pair's entries or, where it is seen in part, puts its
             four children into the queue of the next round
  find       what an edit asks of the leaves there are (see below); confirm decides the leaves that need a look at their segments

An update is a chain of launches that hand their lists on to each other on the GPU (Links); how long the lists are the host
reads once, at the end. As many rounds are launched as the last update needed; when pairs are left the host goes on. When
the room for new rows was too small it makes more and repeats the chain from ``tree`` on.

What an edit leaves as it was. Surfaces and blockers that have made the same rigid motion since the last update are one body, and so
are all that have not moved (coflo.physical.shapes.Moves). Between two surfaces of a body no leaf changes, whatever the body did;
between surfaces of different bodies the leaves are dropped and their root links followed anew. Of the leaves that stay those
are evaluated again that end on a patch whose covered part has changed, for which a blocker of another body meets other
segments than before the edit (a mesh: one of whose segments meets the box of the mesh before or after it), or, where the
leaf was split for its visibility, whose bundle the blocker's bound can meet then. All other leaves keep their entries.

Storage. An entry is a row of ``data``: twelve numbers of 32 bits (COLUMNS), of which ``row``, ``col``, ``coef``, ``cell``,
``sender`` and ``ang`` are views; the hat weights of a generator's gather are derived from them. A leaf is a pair of element
addresses of 32 bits (``codes``). New rows take the places of dropped ones, so an update touches the rows that change.

Blockers. Spheres, boxes and rectangles are met in closed form, meshes by the ray tracing units, which hold their triangles
(coflo.physical.shapes, ray_kernel). ``occluder`` only says whether meshes hide anything: any true value.

Precision. The kernels work in single precision (``double=True`` for the reference's). Points of a scene of a few metres then lie
within a micrometre of their place. What must not depend on that has a margin above it: elements in one plane do not see each
other, a blocker is taken 1e-5 of its size smaller, so that segments that only touch it pass. The poses, and with them the
patches' corners and edges, are computed in double precision and rounded once, so an update meets the same numbers as a
build from nothing.

The surface data of the kernels (``Grids``): a patch that is a parallelogram of a plane is its corner, two edges and a frame; only the
others (on spheres and meshes) have tables of points.
"""

import time
from pathlib import Path

import torch

from ..physical.cuda_kernel import Program
from ..physical.ray_kernel import ray_kernel
from ..physical.shapes import Shapes
from .links import DT, INSIDE, Elements, LinkRelation, plane_patches, reaches, rest_frames, rest_planes, rest_poses

COLUMNS = ("row", "col", "cell", "sender", "owner", "coef", "zz", "hz", "pp", "hp", "zs", "ps")     # five integers, seven floats
WIDTH = len(COLUMNS)
SPLIT = 1 << 31                         # in a leaf's sender address: the leaf is split further for its visibility
TALLY = ("free", "gone", "again", "fresh", "lost", "new", "low", "high", "maybe")       # what the kernels of an update count
LANES = 1 << 23                         # root links of one launch (the display waits for it)
SEERS, SHARE = 1 << 20, 1 << 22         # lanes of a round, and pairs that they share: how many there are is not known at its launch. (Sixteen rays a pair:
                                        # four times as many pairs held the GPU, and with it the display, for a fifth of a second)


def unpack(code):
    """Element (patch, level, i, j) from its address: 16 + 3 + 6 + 6 bits."""
    return (code >> 15) & 0xffff, (code >> 12) & 7, (code >> 6) & 63, code & 63


class Grids:
    """Rest-frame data of the patches, for elements of the levels 0 .. L. ``plane`` [NP, 5, 3]: corner, edges along u and
    v, normal and tangent of the flat patches. ``bent`` [curved patches, points, 3, 3]: point, normal and tangent of the curved ones
    at the nodes of the finest grid, which hold the corners of every level and the centres of all levels but the finest,
    then at the centres of the finest cells. ``radius`` [curved patches, elements]: how far from its centre each element reaches."""

    def __init__(self, car, L, dtype=torch.float32):
        dev, P = car.device, int(car.NP)
        if L > 6 or P > 1 << 16:
            raise ValueError("element addresses hold levels up to 6 and 65,536 patches")
        self.L, self.P = L, P
        self.flat = plane_patches(car)
        p, c = torch.nonzero(self.flat)[:, 0], torch.nonzero(~self.flat)[:, 0]
        self.plane = torch.zeros((P, 5, 3), dtype=DT, device=dev)
        if len(p):
            self.plane[p] = rest_planes(car, p)
        self.curved = c
        self.row = torch.full((P,), -1, dtype=torch.long, device=dev)                # in ``bent``; -1 on a plane
        self.row[c] = torch.arange(len(c), device=dev)
        m = 1 << L
        node, mid = torch.arange(m + 1, device=dev).to(DT) / m, (torch.arange(m, device=dev).to(DT) + .5) / m
        square = lambda g: (g.repeat_interleave(len(g)), g.repeat(len(g)))
        u, v = (torch.cat(k) for k in zip(square(node), square(mid)))
        self.points = len(u)
        self.bent = torch.empty((len(c), self.points, 3, 3), dtype=dtype, device=dev)
        self.radius = torch.empty((len(c), (4 ** (L + 1) - 1) // 3), dtype=dtype, device=dev)
        for k in torch.arange(len(c), device=dev).split(256):
            x = rest_frames(car, c[k].repeat_interleave(self.points), u.repeat(len(k)), v.repeat(len(k)))
            self.bent[k] = torch.stack(x, 1).view(len(k), self.points, 3, 3).to(dtype)
            at = x[0].view(len(k), self.points, 3)
            self.radius[k] = (reaches(at[:, :(m + 1) ** 2].reshape(-1, m + 1, m + 1, 3), at[:, (m + 1) ** 2:].reshape(-1, m, m, 3)) * (1 + 1e-6)).to(dtype)
        self.profile = None if getattr(car, "uniform_measure", True) else torch.cat(Elements._profiles(car, L), 1)     # [NP, 2^(L+1) - 1]


class KernelLinkRelation(LinkRelation):
    def __init__(self, car, *args, double=False, **settings):
        """As LinkRelation (``tables``: Grids; the footprints, ``ang``, are always kept). double: arithmetic of the
        kernels in double precision."""
        self.dt = torch.float64 if double else torch.float32
        self.program = Program(Path(__file__).with_suffix(".cu"), real="double" if double else "float")
        reach = max((float(car.rest_pose(s.shape_id)[:3, 3].abs().max()) for s in car.specs), default=0.) + 4 * float(car.patch_area.max()) ** .5
        # (heights over a plane [m], cosines, places along a segment and size of a blocker in its own frame)
        self.margin = (1e-9, 1e-9, 1e-9, INSIDE) if double else (1e-6 * max(reach, 1.), 1e-6, 2e-6, 1 - 1e-5)
        super().__init__(car, *args, **settings)
        self.angles = True

    def _tables(self, L):
        return Grids(self.car, L, self.dt)

    def _clock(self, name):
        """(The launches of an update return before the GPU has done them: there are no times of its steps.)"""

    # ------------------------------------------------------------------------------------------------ what the kernels are given
    def _prepare(self):
        """What belongs to the surfaces and to the rules, once."""
        car, T, dev, new = self.car, self.tab, self.car.device, self.program.struct
        index = lambda x: x.to(torch.int32).contiguous()
        real = lambda x: None if x is None else x.to(self.dt).contiguous()
        per_surface = lambda x: {s: k for s in range(len(car.specs)) if len(k := x[self.surf[x] == s])}
        side = round(len(self._at_r[0]) ** .5)
        if side > 5:
            raise ValueError("the segments of a link are kept as the bits of a 32-bit number: segments <= 5")
        self._patches_of = per_surface(torch.arange(self.P, device=dev))
        self._bent_of = {s: index(T.row[k]) for s, k in per_surface(T.curved).items()}
        self._surface, self._bent_surface = index(self.surf), index(self.surf[T.curved])
        self.planes = torch.empty((self.P, 5, 3), dtype=self.dt, device=dev)       # at the present poses
        self.bent = torch.empty_like(T.bent) if len(T.curved) else None
        self._patches = new("Patches", NP=self.P, nz=car.nz, nphi=car.nphi, L=T.L, points=T.points, surface=self._surface, row=index(T.row), loose=self.loose.contiguous(),
                            area=real(self.area), plane=self.planes, bent=self.bent, radius=T.radius if len(T.curved) else None, profile=real(T.profile),
                            projected=real(car.bin_projected.view(car.nz, car.nphi)[:, 0]),
                            cover=None, exposed=None, covers=0, grid=0)
        flat, cosine, small, inside = self.margin
        self._rules = new("Rules", fine_s=self.eps * self.obin, fine_r=self.eps_r * self.obin, min_level=self.min_level, max_level=self.max_level, max_r=self.max_r,
                          curve=self.curve, vis_level=self.vis_level, cover_level=self.cover_level, side=side, lobe_s=real(self.lobe_s), lobe_r=real(self.lobe_r),
                          flat=flat, cosine=cosine, small=small, inside=inside)
        self.shapes = Shapes(self.program, car, self.blockers, self.fixed_inv)
        self._convex = torch.tensor(self.convex, device=dev)
        self._see = ray_kernel(self.program, "see") if self.shapes.meshes else self.program.see
        self.rounds = 1 + max(self.max_level, self.vis_level) + max(self.max_r, self.vis_level + self.cover_level) - self.r0        # no pair is split more often
        self.deep, self.queued = 1, 1 << 16                                         # rounds and pairs of a round that the last update needed
        self._links = new("Links")

    def place_fixed(self, k, to_unit):
        self.shapes.place(k, to_unit)

    def _pose(self):
        """The patches and the blockers at the carrier's present poses. Returns the Moves since the last call, None at the first one."""
        car = self.car
        if not hasattr(self, "shapes"):
            self._prepare()
        moves = self.shapes.follow()
        moved = [s for s in range(len(car.specs)) if moves is None or moves.bodies[s]]
        if moved:
            pose = rest_poses(car).contiguous()
            self.program.planes(self.P, pose, self._surface, self.tab.plane, self.planes)
            rows = [self._bent_of[s] for s in moved if s in self._bent_of]
            if rows:
                rows = torch.cat(rows)
                self.program.points(len(rows) * self.tab.points, pose, self._bent_surface, rows, self.tab.points, self.tab.bent, self.bent)
        return moves

    def _covers(self):
        """The covered parts of the patches as they are now. Returns the exposure's version."""
        ex = self.exposure
        if ex is None:
            return 0
        ex.update()
        self._patches.set(cover=ex.code, exposed=ex.e if len(ex.e) else None, covers=len(ex.code), grid=ex.grid)
        return ex.version

    def _points(self, p, l, i, j, frame=False):
        """As LinkRelation._points, from the kernels' tables."""
        T, h = self.tab, torch.pow(torch.tensor(.5, dtype=DT, device=p.device), l.to(DT))
        w = self.planes[p].to(DT)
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

    def patch_frames(self):
        """As LinkRelation.patch_frames."""
        T, w = self.tab, self.planes.to(DT)
        x, n, t = w[:, 0] + .5 * (w[:, 1] + w[:, 2]), w[:, 3].clone(), w[:, 4].clone()
        if len(T.curved):
            half = (1 << T.L) // 2                                                  # the middle node of the finest grid; without one the cell's centre
            b = self.bent[:, half * (2 * half + 1) + half if T.L else 4].to(DT)
            x[T.curved], n[T.curved], t[T.curved] = b[:, 0], b[:, 1], b[:, 2]
        return x, n, t, torch.linalg.cross(n, t)

    # ------------------------------------------------------------------------------------------------ build and update
    def _roots(self, moves=None):
        """The root links of the pairs of patches of which one is on a moved surface (without ``moves``: of all): (the kernel's Roots, their
        number)."""
        ends = []
        for allowed in (self.received, self.sent):
            first, then = ([k for s, k in self._patches_of.items() if s in allowed and (moves is None or moves.bodies[s] != 0) == on] for on in (True, False))
            some = first + then
            ends.append((torch.cat(some).to(torch.int32) if some else None, sum(map(len, some)), sum(map(len, first))))
        (receivers, nr, mr), (senders, ns, ms) = ends
        return self.program.struct("Roots", receivers=receivers, senders=senders, nr=nr, ns=ns, mr=mr, ms=ms, r0=self.r0, convex=self._convex,
                                   body=None if moves is None else moves.body), (mr * ns + (nr - mr) * ms) << 2 * self.r0

    def _room(self, size, width, old=None):
        """An array with room for ``size`` rows and some more; it starts with the rows of ``old``."""
        out = torch.empty((size + size // 8 + 1024, width), dtype=torch.int32, device=self.car.device)
        if old is not None:
            out[:len(old)] = old
        return out

    def _renew(self, moves=None, seen=0):
        """Drops, makes and evaluates what the moves and the covers that have changed since the exposure's version ``seen`` ask for; without
        moves everything, from nothing. Returns the counts by name (TALLY)."""
        run, L, dev = self.program, self._links, self.car.device
        index = lambda n: torch.empty(n, dtype=torch.int32, device=dev)
        tally, given = torch.zeros(len(TALLY) + self.rounds + 1, dtype=torch.int32, device=dev), (self._patches, self._rules)
        L.set(rows=self.rows, count=self.count, state=index(self.rows), free=index(self.rows), todo=index(self.rows), maybe=index(self.rows), lost=index(self.count), tally=tally)

        def room():
            L.set(codes=self.codes, data=self.data, leaf_room=len(self.codes), entry_room=len(self.data), even=index(3 * self.queued), odd=index(3 * self.queued), queue_room=self.queued)
        roots, items = self._roots(moves)
        room()
        if self.rows:
            run.find(self.rows, *given, self.shapes.given, L, moves.given, None if self.exposure is None else self.exposure.stamp, seen)
            run.confirm(self.rows, *given, self.shapes.given, L, moves.given)
            run.lose(self.count, L)
        done, deep = 0, self.deep
        while True:
            if not done:
                for first in range(0, items, LANES):
                    run.tree(min(items - first, LANES), *given, roots, L, first)
            deep = max(deep, done + 1)
            for k in range(done, deep):                                             # (how many pairs a round has is on the GPU)
                bound = self.queued if k else len(self.codes) if items else self.rows
                for first in range(0, bound, SHARE):
                    self._see(min(bound - first, SEERS), *given, self.shapes.given, L, k, first, SHARE)
            told = tally.tolist()
            n, queue, done = dict(zip(TALLY, told)), told[len(TALLY):], deep
            leaves, entries = self.rows + max(0, n["fresh"] - n["free"]), self.count - n["lost"] + n["new"]
            if leaves <= len(self.codes) and entries <= len(self.data) and max(queue) <= self.queued:
                if not queue[done]:
                    break
                continue                                                            # pairs wait: on with the rounds
            if leaves > len(self.codes):
                self.codes = self._room(leaves, 2, self.codes[:self.rows])
            if entries > len(self.data):
                self.data = self._room(entries, WIDTH, self.data[:self.count])
            self.queued = max(self.queued, max(queue) + max(queue) // 8)
            tally[TALLY.index("fresh")] = tally[TALLY.index("new")] = tally[len(TALLY):] = 0
            room()
            done = 0
        self.deep = 1 + sum(k > 0 for k in queue)
        gap = n["lost"] - n["new"]
        if gap > 0:                                                                 # the places that stay empty are filled from the end
            low, high, mark = index(gap), index(gap), torch.zeros(gap, dtype=torch.bool, device=dev)
            run.holes(gap, L, entries, low, mark)
            run.rest(gap, L, entries, high, mark)
            run.fill(gap, L, low, high)
        self.rows, self.count = leaves, entries
        L.set(state=None, free=None, todo=None, maybe=None, lost=None, tally=None)
        self._finish()
        return n

    def _build(self, senders, receivers, r0):
        named = lambda names: range(len(self.car.specs)) if names is None else [self.car.index[n] for n in names]
        self.sent, self.received = named(senders), named(receivers)
        self._seen, self.rows, self.count = self._covers(), 0, 0
        items, own = self._roots()[1], sum(len(k) ** (2 if self.convex[s] else 1) for s, k in self._patches_of.items() if s in self.sent and s in self.received)
        self.codes, self.data = self._room(items, 2), self._room(0, WIDTH)
        leaves = self._renew()["fresh"]
        self.codes = self._room(self.rows, 2, self.codes[:self.rows])               # (the first room was a guess)
        self.stats = dict(roots=items - (own << 2 * r0), leaves=leaves, entries=self.count)

    def update(self):
        """Bring the relation to the carrier's current poses. Returns counts of what was rebuilt, re-evaluated, kept."""
        t0 = time.perf_counter()
        seen, live = self._seen, self.stats["leaves"]
        self._seen = self._covers()
        moves = self._pose()
        if not moves and self._seen == seen:                                        # the entries hold as they are
            return dict(moved_surfaces=0, leaves=live, leaves_rebuilt=0, leaves_reevaluated=0, leaves_kept=live,
                        entries=self.count, entries_kept=self.count, entries_new=0)
        n = self._renew(moves, seen)
        self.seconds = time.perf_counter() - t0
        leaves = live - n["gone"] + n["fresh"]
        self.stats = dict(self.stats, leaves=leaves, entries=self.count)
        return dict(moved_surfaces=sum(k > 0 for k in moves.bodies), leaves=leaves, leaves_rebuilt=n["fresh"], leaves_reevaluated=n["again"], leaves_kept=live - n["gone"] - n["again"],
                    entries=self.count, entries_kept=self.count - n["new"], entries_new=n["new"])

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
