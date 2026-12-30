"""The link relation of ``coflo.transport.links`` in kernels.

The relation, its rules and its selective update are those of ``LinkRelation``, which stays the reference (the tests compare the
two entry by entry, in double precision). There every round of splitting is some dozens of tensor operations over all links.
On a current GPU the arithmetic of a million links takes a fraction of a millisecond in single precision; what costs time
is the way there. The kernels (links_kernels.cu, coflo.physical.cuda_kernel) are:

  tree       root links, of all patches (a build from nothing) or of moved ones -> geometry leaves. This takes the two elements
             only. A lane follows a root link down its tree of splits, depth first (Walk). Where two patches touch the tree has
             more than a thousand leaves
  rounds     geometry leaves, new ones and those that have to be evaluated again -> entries. A round tests the segments of every
             pair against the blockers, and writes the pair's entries or, where it is seen in part, puts its four children into
             the queue of the next round. It is three kernels: ask (the pair's closed form and what stops its segments without a
             ray), trace (the rays) and settle (the entries or the children). The rays have a kernel to themselves because all
             that a kernel with rays computes beside them is slow there, and in a large round lanes for the pairs that ask alone
             (LISTED): a lane without a ray between lanes that trace does not let them finish sooner
  find       what an edit asks of the leaves there are (see below); confirm decides the leaves that need a look at their segments

An update is a chain of launches that hand their lists on to each other on the GPU (Links). How long the lists are the host
reads where a launch needs it: a launch of a kernel with rays has a lane for every item and no more (it waits for the device then,
some eight times an update). When the room for new rows was too small it makes more and repeats the chain from ``tree`` on.

What an edit leaves as it was. Surfaces and blockers that have made the same rigid motion since the last update are one body, and so
are all that have not moved (coflo.physical.shapes.Moves). Between two surfaces of a body no leaf changes, whatever the body did;
between surfaces of different bodies the leaves are dropped and their root links followed anew. Of the leaves that stay those
are evaluated again that end on a patch whose covered part has changed, for which a blocker of another body meets other
segments than before the edit, or, where the leaf was split for its visibility, whose bundle the blocker's bound can meet then.
All other leaves keep their entries.
What a mesh that moved changes is found in three steps. A leaf between surfaces that stand, the hull of whose patches is clear of every
box that holds a moved shape as it stood and as it stands, is kept without a look at its elements (find: this is what most leaves
are, and all that the kernel over all leaves does). Of the others the segments themselves are asked (confirm, Links.seen): what each
one met when it was last traced is kept, sixteen bits a leaf, and still holds for all meshes that stand; so a segment that passed asks
the moved meshes as they stand, one that was stopped asks them as they stood, and only one that a moved mesh did stop asks all
meshes. The leaf is evaluated again only when a segment's answer is another one, and then without a ray. Leaves within a body that
has moved, and relations with more than sixteen segments a link, take the test by the meshes' boxes instead: one is evaluated again
when one of its segments meets the box of a mesh of another body before or after the edit.

What is kept within a body that moved are the numbers of an earlier pose. They are those of a build from nothing but for the rounding of
the body's motion: the last digits of a coefficient, and the answer of a segment that grazes a mesh of the body itself (on the moving Dining
Room, at the seven frames that were looked at, at most 2,180 of 19 M leaves are kept so, with some two hundred such segments, and only entries within
two lamps differ from a build's). Such a leaf is marked (CARRIED) until it is evaluated again. When its body stands, what is kept of its segments is that of
the earlier pose as well, so it takes the test by the boxes then, not that by its segments, and has the numbers of the present pose as soon as
something moves near it.

``within`` (off by default) asks the segments of the leaves within a moved body as well, against all meshes, and keeps a leaf whose
segments meet what they met. In a room whose walls are one mesh the test by boxes evaluates every such leaf again at every edit,
since the box of the walls holds them all. What is kept that way are the numbers of the pose at which the leaf was last evaluated:
they are those of a build from nothing but for the rounding of the body's motion, and no longer bit for bit (as above).

``probe`` (0: off, the default) is a rule of the relation that gives up exactness for rays: of a bundle's segments that many are
traced first; where all of them pass, or none, the others are taken to do the same. A build and an update follow it alike, so that
an update still equals a build with the same setting.

Storage. An entry is a row of ``data``: twelve numbers of 32 bits (COLUMNS), of which ``row``, ``col``, ``coef``, ``cell``,
``sender`` and ``ang`` are views; the hat weights of a generator's gather are derived from them. A leaf is a pair of element
addresses of 32 bits (``codes``; the highest bit of each is a mark, CARRIED and SPLIT, and both are -1 in an empty row), and the bits of its
segments (``seen``). New rows take the places of dropped ones, so an update touches the rows that change.

``fans`` (off by default) keeps with every entry how its light lies over the receiver's element, where the receiver is a curved patch. An entry is one number for the whole element, and on a flat
wall seen from afar the light is the same all over it. A patch of a jug goes round half of its body: a window lights one side of it and not the other. The segments of the link know
that (they start in the 4 x 4 cells of the element, with the normal that the surface has there, and pass or do not), and the coefficient is their mean. With ``fans`` they are written down one by one
(Links.fans, sixteen bytes an entry), for a reader that looks at the surface from close by (LinkCoupling.apply, ``seen``). No ray and no other link is asked for that; the coefficients are the same.

Blockers. Spheres, boxes and rectangles are met in closed form, meshes by the ray tracing units, which hold their triangles
(coflo.physical.shapes, ray_kernel). ``occluder`` only says whether meshes hide anything: any true value.

Precision. The kernels work in single precision (``double=True`` for the reference's). Points of a scene of a few metres then lie
within a micrometre of their place. What must not depend on that has a margin above it: elements in one plane do not see each
other, a blocker is taken 1e-5 of its size smaller, so that segments that only touch it pass. The poses, and with them the
patches' corners and edges, are computed in double precision and rounded once, so an update meets the same numbers as a
build from nothing. For the same reason nothing that a relation is made with depends on the poses it is made at: the tables hold rest
frames (links.at_rest), and the margin for heights over a plane, which grows with the scene, is taken from the poses that the carrier
was made with (links.made_at). It does not follow an object that is taken many times farther away than the scene is wide.

The surface data of the kernels (``Grids``): a patch that is a parallelogram of a plane is its corner, two edges and a frame; only the
others (on spheres and meshes) have tables of points.
"""

import math
import time
from pathlib import Path

import torch

from ..physical.cuda_kernel import Program, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.shapes import Shapes
from .links import DT, INSIDE, Elements, LinkRelation, made_at, plane_patches, reaches, rest_frames, rest_planes, rest_poses

BENDS = .05                             # radians: a patch whose normals leave their mean by no more counts as flat for its fans
COLUMNS = ("row", "col", "cell", "sender", "owner", "coef", "zz", "hz", "pp", "hp", "zs", "ps")     # five integers, seven floats
WIDTH = len(COLUMNS)
SPLIT = 1 << 31                         # in a leaf's sender address: the leaf is split further for its visibility
CARRIED = 1 << 31                       # in a leaf's receiver address: its body has moved since the leaf was last evaluated
TALLY = ("free", "gone", "again", "fresh", "lost", "new", "low", "high", "maybe", "askers")     # what the kernels of an update count
CENSUS = ("looked", "rays_now", "rays_before", "rays_all", "other", "by_box", "within", "rays_within")     # with ``census``: what sift and confirm did (leaves between surfaces that stand
EACH = ("pairs", "asking", "rays", "stopped", "wrote", "split")         # that were asked segment by segment, their rays against the moved meshes as they stand, as they stood, and against all;
                                                                        # leaves set to be evaluated again by the other rules, of them by a mesh's box; leaves within moved bodies that were asked,
                                                                        # their rays), then of every round
LANES = 1 << 23                         # root links of one launch (the display waits for it)
SHARE = 1 << 22                         # pairs of one launch of a round (sixteen rays a pair: the display waits for them)
LISTED = 1 << 18                        # from so many pairs on a launch of a round lists those that ask for rays, and the rays have a lane for each of these alone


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
    by_size = False                             # the coefficient of an entry is the plain mean of its segments, whatever the size of the cells they start in

    def __init__(self, car, *args, double=False, probe=0, within=False, fans=False, **settings):
        """As LinkRelation (``tables``: Grids; the footprints, ``ang``, are always kept). double: arithmetic of the
        kernels in double precision. probe: 0, or how many of a link's segments are traced first (see the module text): the
        relation is then another one, not exact. within: an update keeps the leaves within a moved body whose segments meet what
        they met (see there). fans: keep with the entries of curved receivers how their light lies over them (see there). census: set it to have ``told`` say
        what the kernels of the last update did."""
        self.dt = torch.float64 if double else torch.float32
        self.probe, self.within, self.census, self.told = int(probe), bool(within), False, {}
        self.with_fans, self.fans = bool(fans), None                               # .. [entries' room, 4] int32: sixteen bytes a row (links_kernels.cu, Links.fans)
        self.program = Program(Path(__file__).with_suffix(".cu"), real="double" if double else "float")
        reach = float(made_at(car).abs().max()) + 4 * float(car.patch_area.max()) ** .5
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
        if self.with_fans and side != 4:
            raise ValueError("a fan has a byte for each of 4 x 4 segments: segments=4")
        self.bends = torch.zeros(self.P, dtype=torch.bool, device=dev)
        if len(T.curved):
            n = T.bent[:, :, 1]
            self.bends[T.curved] = (n * torch.nn.functional.normalize(n.mean(1), dim=1)[:, None]).sum(2).amin(1) < math.cos(BENDS)
        self._patches_of = per_surface(torch.arange(self.P, device=dev))
        self._bent_of = {s: index(T.row[k]) for s, k in per_surface(T.curved).items()}
        self._surface, self._bent_surface = index(self.surf), index(self.surf[T.curved])
        self.planes = torch.empty((self.P, 5, 3), dtype=self.dt, device=dev)       # at the present poses
        self.bent = torch.empty_like(T.bent) if len(T.curved) else None
        self._patches = new("Patches", NP=self.P, nz=car.nz, nphi=car.nphi, L=T.L, points=T.points, surface=self._surface, row=index(T.row), loose=self.loose.contiguous(),
                            area=real(self.area), plane=self.planes, bent=self.bent, radius=T.radius if len(T.curved) else None, profile=real(T.profile),
                            projected=real(car.bin_projected.view(car.nz, car.nphi)[:, 0]),
                            cover=None, exposed=None, covers=0, grid=0, bends=self.bends)
        flat, cosine, small, inside = self.margin
        self._rules = new("Rules", fine_s=self.eps * self.obin, fine_r=self.eps_r * self.obin, min_level=self.min_level, max_level=self.max_level, max_r=self.max_r,
                          curve=self.curve, vis_level=self.vis_level, cover_level=self.cover_level, side=side, probe=self.probe, within=int(self.within), lobe_s=real(self.lobe_s),
                          lobe_r=real(self.lobe_r), flat=flat, cosine=cosine, small=small, inside=inside)
        self.shapes = Shapes(self.program, car, self.blockers, self.fixed_inv)
        self._convex = torch.tensor(self.convex, device=dev)
        self._trace = ray_kernel(self.program, "trace") if self.shapes.meshes else None           # (no mesh: no ray)
        self._confirm = ray_kernel(self.program, "confirm") if self.shapes.meshes else None
        self.rounds = 1 + max(self.max_level, self.vis_level) + max(self.max_r, self.vis_level + self.cover_level) - self.r0        # no pair is split more often
        self.queued = 1 << 16                                                       # room for the pairs of a round
        self.boxes = torch.empty((self.P, 6), dtype=self.dt, device=dev)            # around every patch, at the present poses
        self._links, self._meshes = new("Links"), new("Meshes", count=0, large=None)

    def place_fixed(self, k, to_unit):
        self.shapes.place(k, to_unit)

    def _pose(self):
        """The patches and the blockers at the carrier's present poses. Returns the Moves since the last call, None at the first one."""
        car = self.car
        if not hasattr(self, "shapes"):
            self._prepare()
        moves = self.shapes.follow()
        if moves is None and self.shapes.meshes is not None:
            order = self.shapes.largest()
            self._meshes.set(count=len(order), large=upload(order, torch.int32))
        moved = [s for s in range(len(car.specs)) if moves is None or moves.bodies[s]]
        if moved:
            pose = rest_poses(car).contiguous()
            self.program.planes(self.P, pose, self._surface, self.tab.plane, self.planes)
            rows = [self._bent_of[s] for s in moved if s in self._bent_of]
            if rows:
                rows = torch.cat(rows)
                self.program.points(len(rows) * self.tab.points, pose, self._bent_surface, rows, self.tab.points, self.tab.bent, self.bent)
            self.program.hold(self.P, self._patches, 4 * self.margin[0], self.boxes)
        return moves

    def _movers(self, moves):
        """The shapes that have moved against the body that stands, for find and confirm (the kernels' Movers)."""
        moved = self.shapes.moved(moves)
        return self.program.struct("Movers", count=moved.count, forms=moved.forms, reach=upload(moved.reach, self.dt) if moved.count else None, now=moved.now, before=moved.before)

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
        census = torch.zeros(len(CENSUS) + len(EACH) * (self.rounds + 1), dtype=torch.int32, device=dev) if self.census else None
        L.set(rows=self.rows, count=self.count, state=index(self.rows), free=index(self.rows), todo=index(self.rows), maybe=index(self.rows), lost=index(self.count), tally=tally,
              census=census, mask=None, term=None, asks=None)

        def room():
            if self.seen is not None and len(self.seen) < len(self.codes):
                self.seen = torch.cat((self.seen[:self.rows], index(len(self.codes) - self.rows)))
            if self.with_fans and (self.fans is None or len(self.fans) != len(self.data)):
                old, self.fans = self.fans, torch.zeros((len(self.data), 4), dtype=torch.int32, device=dev)
                if old is not None and self.count:
                    self.fans[:self.count] = old[:self.count]
            L.set(codes=self.codes, data=self.data, seen=self.seen, leaf_room=len(self.codes), entry_room=len(self.data), even=index(3 * self.queued), odd=index(3 * self.queued),
                  queue_room=self.queued, fans=self.fans)
        roots, items = self._roots(moves)
        room()
        if self.rows:
            movers = self._movers(moves)
            run.find(self.rows, self._patches, L, moves.given, movers, self.boxes, None if self.exposure is None else self.exposure.stamp, seen)
            maybe = int(tally[TALLY.index("maybe")])                                # (waits for the device: a lane of confirm for every leaf that is open)
            for first in range(0, maybe, SHARE):
                run.sift(min(maybe - first, SHARE), *given, self.shapes.given, self._meshes, L, moves.given, movers, first)
                if self._confirm is not None and self.seen is not None:
                    self._confirm(min(maybe - first, SHARE), *given, self.shapes.given, L, moves.given, movers, first)
            run.lose(self.count, L)
        while True:
            for first in range(0, items, LANES):
                run.tree(min(items - first, LANES), *given, roots, L, first)
            told = tally.tolist()
            n = dict(zip(TALLY, told))
            leaves, queue, k = self.rows + max(0, n["fresh"] - n["free"]), n["again"] + n["fresh"], 0
            if leaves > len(self.codes):                                            # the leaves have no room: more of it, and the tree again
                self.codes = self._room(leaves, 2, self.codes[:self.rows])
                tally[TALLY.index("fresh")] = 0
                room()
                continue
            work = max(min(queue, SHARE), self.queued)
            L.set(mask=index(work), term=torch.empty(work, dtype=self.dt, device=dev), asks=index(work))
            askers = TALLY.index("askers")
            while queue and queue <= (self.queued if k else queue):                 # the rounds, as long as there are pairs
                for first in range(0, queue, SHARE):
                    lanes = min(queue - first, SHARE)
                    tally[askers] = 0
                    run.ask(lanes, *given, self.shapes.given, self._meshes, L, k, first)
                    if self._trace is not None:
                        listed = lanes >= LISTED                                    # (waits for the device: how many pairs ask)
                        self._trace(int(tally[askers]) if listed else lanes, *given, self.shapes.given, L, k, first, int(listed))
                    run.settle(lanes, *given, L, k, first)
                told, k = tally.tolist(), k + 1
                queue = told[len(TALLY) + k]
            n = dict(zip(TALLY, told))
            entries = self.count - n["lost"] + n["new"]
            if not queue and entries <= len(self.data):
                break
            if entries > len(self.data):
                self.data = self._room(entries, WIDTH, self.data[:self.count])
            self.queued = max(self.queued, queue + queue // 8)
            tally[TALLY.index("fresh")] = tally[TALLY.index("new")] = tally[len(TALLY):] = 0
            if census is not None:
                census[len(CENSUS):] = 0
            room()
        gap = n["lost"] - n["new"]
        if gap > 0:                                                                 # the places that stay empty are filled from the end
            low, high, mark = index(gap), index(gap), torch.zeros(gap, dtype=torch.bool, device=dev)
            run.holes(gap, L, entries, low, mark)
            run.rest(gap, L, entries, high, mark)
            run.fill(gap, L, low, high)
        if census is not None:
            said = census.tolist()
            self.told = dict(zip(CENSUS, said), **{f"{name}_{r}": said[len(CENSUS) + len(EACH) * r + j] for r in range(k) for j, name in enumerate(EACH)}, maybe=n["maybe"], rounds=k)
        self.rows, self.count = leaves, entries
        L.set(state=None, free=None, todo=None, maybe=None, lost=None, tally=None, census=None, mask=None, term=None, asks=None)
        self._finish()
        return n

    def _build(self, senders, receivers, r0):
        named = lambda names: range(len(self.car.specs)) if names is None else [self.car.index[n] for n in names]
        self.sent, self.received = named(senders), named(receivers)
        self._seen, self.rows, self.count = self._covers(), 0, 0
        items, own = self._roots()[1], sum(len(k) ** (2 if self.convex[s] else 1) for s, k in self._patches_of.items() if s in self.sent and s in self.received)
        self.codes, self.data = self._room(items, 2), self._room(0, WIDTH)
        self.seen = torch.empty(0, dtype=torch.int32, device=self.car.device) if len(self._at_r[0]) <= 16 else None      # (two times sixteen bits a leaf)
        leaves = self._renew()["fresh"]
        self.codes = self._room(self.rows, 2, self.codes[:self.rows])               # (the first room was a guess)
        self.seen = None if self.seen is None else self.seen[:len(self.codes)].clone()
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
            order = torch.argsort(patch, stable=True)
            self.data[:self.count] = self.data[order]
            if self.fans is not None:
                self.fans[:self.count] = self.fans[order]
            patch = torch.div(self.data[:self.count, 0], self.NB, rounding_mode="floor").contiguous()
            self.first = torch.searchsorted(patch, torch.arange(self.P + 1, dtype=torch.int32, device=patch.device))
        whole = self.data[:self.count]
        self.row, self.col, self.cell, self.sender, self.owner = (whole[:, k] for k in range(5))
        real = whole.view(torch.float32)
        self.coef, self.ang = real[:, 5], real[:, 6:12]
        self._hats = {}

    # ------------------------------------------------------------------------------------------------ what follows from the entries
    def shares(self, P):
        """F [P, P] of LinkCoupling.form_factors, from all entries in one pass."""
        F = torch.zeros(P * P, dtype=torch.float32, device=self.car.device)
        self.program.factors(self.count, self.data, self.NB, P, self.car.bin_projected.float().contiguous(), F)
        return F.view(P, P)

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
        c = c[c[:, 0] != -1]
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
