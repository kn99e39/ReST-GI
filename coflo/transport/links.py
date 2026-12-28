"""Link relation: the coupling between surface elements built without tracing rays, updated in part after rigid edits.

Status: introduced by WL145 as a candidate coupling for the canonical path; it is not the default coupling of
``coflo.transport.compose`` until the owner adopts it.

Every surface element (a cell of a patch's chart at some level) is tabulated once in the rest frame of its surface:
centre, normal, tangent and the cell corners. A pose is then a rigid map per surface, and nothing in the build calls
the carrier's chart functions.

The build has two stages.
  geometry leaves  candidate links (receiver element, sender element) are split until both elements are small as seen
                   from the other one. This depends only on the two surfaces and their relative pose.
  entries          each geometry leaf gets its closed-form term (exact projected solid angle of the sender element,
                   as the centre of the receiver element sees it) and the visible share of its segments, tested in
                   closed form against the blockers whose bound its bundle can meet (splitting further while partly
                   blocked). The entries of a leaf depend on the leaf and on those blockers only. Where the receiver
                   element is still too large for its centre to stand for it when its splits have come to their end
                   (max_r), and the sender's whole patch is less than a quarter of it, the term is taken the other way round: the
                   projected solid angle of the receiver element as the sender's centre sees it, times the ratio of
                   their areas. A small object close above a large patch would otherwise send it many times its light.
                   Where one of the elements is loose (below) the segments that test the visibility give the term as well.

``update`` after a rigid edit (``carrier.set_pose``) rebuilds the geometry leaves of the links that have a moved
surface at one end, re-evaluates the other leaves whose bundle meets a moved surface's bound before or after the edit
or that end on a patch whose covered part has changed, and keeps every other entry as it is; the result equals a build
from nothing, entry by entry.

Blockers are the carrier's analytic objects (sphere, box), named free-standing rectangles and fixed geometry given by
the caller, tested in closed form. Mesh surfaces block with ``occluder`` (kernel relation only): the segments of a link
that can meet a mesh's bound are tested against its triangles, also where the link starts or ends on that mesh (a mesh is
not convex), with the part of a segment inside the reach of a curved end element left out, since the flat cell that stands
for the element is not on the surface. Without it mesh surfaces do not block.

Patches. One that is a parallelogram of a plane is its corner and its edges, on a mesh as anywhere (``plane_patches``). On
the others of a mesh the cells of the chart do not stand for the surface: a patch may be a ring, or go around an edge, so that the four
corners of a cell lie together or on either side of a hole. The elements of such a patch are called loose. The segments of a link with a
loose element start and end at points of the surface, and the transfer is the mean over the segments that pass of the
cosines at both ends over the squared distance (``joined``), with the direction between their mean ends. How far a loose
element reaches is measured on its points.

Element areas. An element's area is its patch's area times the share of the patch its chart cell holds
(``Elements.share``): 4^-level on a chart that is uniform in area, the integral of the chart's area density on a
weighted chart (mesh charts of the atlas partition).

``LinkRelation`` is the reference implementation on tensors; ``coflo.transport.links_kernels.KernelLinkRelation`` is the
same relation in kernels and is the one to use.
"""

import copy
import math
import time

import numpy as np
import torch

from ..geometry.surfaces import _stretch

DT = torch.float64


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


INSIDE = 1 - 1e-9              # a blocker's half size in its own frame, as the segment tests take it (segment_hits)


def segment_hits(kind, inv, x, d):
    """Whether the segments x + s d, 0 <= s <= 1, meet a blocker: the unit sphere, the [-1, 1]^3 box or the [-1, 1]^2
    rectangle in the plane z = 0 of its own frame (``inv``: world to that frame). A blocker is taken a little smaller
    than it is, so that a segment which only touches it (in the plane of a face, through an edge) passes. Segments
    between the elements of a regular chart do so exactly, and rounding must not decide them."""
    xo = x @ inv[:3, :3].T + inv[:3, 3]
    do = d @ inv[:3, :3].T
    if kind == "sphere":
        s = (-(xo * do).sum(-1) / (do * do).sum(-1).clamp_min(1e-30)).clamp(0, 1)
        c = xo + s[..., None] * do
        return (c * c).sum(-1) < INSIDE
    if kind == "rect":
        dz = do[..., 2]
        s = -xo[..., 2] / torch.where(dz.abs() < 1e-30, torch.full_like(dz, 1e-30), dz)
        p = xo + s[..., None] * do
        return (s > 1e-9) & (s < 1 - 1e-9) & (p[..., 0].abs() <= INSIDE) & (p[..., 1].abs() <= INSIDE)
    safe = torch.where(do.abs() < 1e-30, torch.full_like(do, 1e-30), do)
    a, b = (-INSIDE - xo) / safe, (INSIDE - xo) / safe
    near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
    return (near < far - 1e-9) & (far > 1e-9) & (near < 1 - 1e-9)


def azimuth_sectors(phf, ap, nphi):
    """The sectors an azimuth interval covers. phf [n]: its centre in turns; ap [n]: its half width in turns, at most
    half a turn less half a sector (``AP_MAX``), so that no sector is met twice. One row per sector an interval
    overlaps: (interval, sector, share of the interval, centre of the overlap in the sector's coordinate, half width
    of the overlap in sectors). Intervals up to a sector wide are cut in a window of three sectors; the wider ones
    (directions near the normal, where a small solid angle spans many sectors) in a window of all of them."""
    kk = torch.clamp(torch.floor(phf * nphi), 0, nphi - 1)
    wide = ap > .5 / nphi
    rows = []
    for mask, h in ((~wide, 1), (wide, nphi // 2)):
        i = torch.nonzero(mask)[:, 0]
        if not len(i):
            continue
        offs = torch.arange(-h, h + 1, dtype=phf.dtype, device=phf.device)
        e0 = (kk[i, None] + offs[None]) / nphi
        lo = torch.maximum((phf[i] - ap[i])[:, None], e0)
        hi = torch.minimum((phf[i] + ap[i])[:, None], e0 + 1 / nphi)
        fp = (hi - lo).clamp_min(0)
        fp[fp.sum(1) <= 0, h] = 1.                                               # degenerate: the direction's own sector
        fp = fp / fp.sum(1, keepdim=True)
        a, o = torch.nonzero(fp > 0, as_tuple=True)
        rows.append((i[a], torch.remainder(kk[i[a]] + offs[o], nphi).long(), fp[a, o],
                     (((lo + hi) / 2 - e0) * nphi).clamp(0, 1)[a, o], ((hi - lo) * nphi / 2).clamp_min(0)[a, o]))
    if not rows:
        e = torch.zeros(0, dtype=phf.dtype, device=phf.device)
        return e.long(), e.long(), e, e, e
    return tuple(torch.cat([r[k] for r in rows]) for k in range(5))


def ap_max(nphi):
    """Largest half width (turns) of a footprint in azimuth: all sectors but one."""
    return (nphi - 1) / (2 * nphi)


def rest_poses(car):
    """[surfaces, 4, 4]: the rigid maps from the rest frames of the carrier's surfaces to the world at its current poses
    (SurfaceCarrier.rest_pose of each; the stretch of an analytic surface is found once, poses do not change it)."""
    kept = car.__dict__.setdefault("_rest_poses", {})
    if "unstretch" not in kept:
        kept["unstretch"] = torch.stack([car._charts[i][1].cpu() if i in car._charts else torch.linalg.inv(_stretch(sp.to_world)) for i, sp in enumerate(car.specs)])
    if kept.get("revision") != car.pose_revision:
        if "host" not in kept:
            kept["host"], kept["of"] = torch.empty((len(car.world), 4, 4), dtype=DT), [None] * len(car.world)
        moved = [i for i, pair in enumerate(car.world) if kept["of"][i] is not pair]
        for i in moved:
            kept["of"][i] = car.world[i]
        if moved:
            kept["host"][moved] = torch.stack([car.world[i][0] for i in moved]) @ kept["unstretch"][moved]
        kept["poses"] = kept["host"].to(car.device, non_blocking=True)
        kept["revision"] = car.pose_revision
    return kept["poses"]


def rest_poses_on_host(car):
    """rest_poses on the host, for who sends them to the device by a stream of his own."""
    rest_poses(car)
    return car.__dict__["_rest_poses"]["host"]


def made_at(car):
    """[surfaces, 3]: where the rest frames of the carrier's surfaces stood in the world at the poses it was made with (on the host). No edit changes it."""
    rest_poses(car)
    return (torch.stack([torch.as_tensor(s.to_world, dtype=DT).reshape(4, 4) for s in car.specs]) @ car.__dict__["_rest_poses"]["unstretch"])[:, :3, 3]


def at_rest(car):
    """The carrier with every surface in its rest frame, as if that were the world: for what belongs to the surfaces and to no pose. (Points taken in the
    world and led back by the inverse of the present poses differ in their last digits from one pose to the next, and what is made from them later than an
    edit would not equal what was made before it.)"""
    kept = car.__dict__
    if "_at_rest" not in kept:
        one, still = torch.eye(4, dtype=DT, device=car.device), copy.copy(car)
        still._charts = {i: (chart, one) for i, (chart, _) in car._charts.items()}
        stretch = [None if i in car._charts else _stretch(s.to_world) for i, s in enumerate(car.specs)]
        still._matrices = [(one, one) if m is None else (m.to(car.device), torch.linalg.inv(m).to(car.device)) for m in stretch]
        kept["_at_rest"] = still
    return kept["_at_rest"]


def rest_frames(car, p, u, v):
    """Point, normal and tangent (float64) at chart points (patch p, u, v), in the rest frames of their surfaces; the same numbers whatever the poses are
    (at_rest). On a mesh the frame comes with the point: the direction at azimuth 0 of a bin of the first ring lies in the plane of normal and
    tangent (looking the point up again costs more than the point). Elsewhere it is the carrier's frame at the point."""
    dev, car = car.device, at_rest(car)
    along = torch.full((1,), car.nphi // 2, dtype=torch.long, device=dev)         # the bin that starts at the tangent
    q = torch.stack((u, v, torch.full_like(u, .5), torch.zeros_like(u)), -1)
    x, n, w = car.rays(p, along.expand(len(p)), q)
    t = w - n * (w * n).sum(-1, keepdim=True)
    t = t / torch.linalg.norm(t, dim=-1, keepdim=True)
    s = car.patch_surface[p]
    on_mesh = torch.tensor([sp.kind == "mesh" for sp in car.specs], dtype=torch.bool, device=dev)
    k = torch.nonzero(~on_mesh[s])[:, 0]
    if len(k):
        _, _, _, t[k], _, n[k] = car.locate(s[k], x[k], patch=p[k])
    return x, n, t


def rest_planes(car, p):
    """[n, 5, 3]: corner, edges along u and v, normal and tangent of patches of planes (p [n]), in the rest frames of their surfaces."""
    at = lambda u, v: rest_frames(car, p, torch.full((len(p),), u, dtype=DT, device=p.device), torch.full((len(p),), v, dtype=DT, device=p.device))
    corner, (_, n, t) = at(0., 0.)[0], at(.5, .5)                                # (a corner of a box belongs to three faces)
    return torch.stack((corner, at(1., 0.)[0] - corner, at(0., 1.)[0] - corner, n, t), 1)


def plane_patches(car):
    """[NP] bool: the patches that are a parallelogram of a plane, with an even chart and one frame: all of rectangles and boxes, and those of meshes that
    are so. Found once: an edit does not change it."""
    if "_plane_patches" not in car.__dict__:
        dev, n = car.device, 8
        plane = torch.tensor([f[1] == "rect" for f in car._faces], device=dev)[car.patch_face]
        g = (torch.arange(n, dtype=DT, device=dev) + .5) / n
        u, v = g.repeat_interleave(n), g.repeat(n)
        for p in torch.nonzero(mesh_patches(car) & ~plane)[:, 0].split(1024):
            x, nrm, t = (y.view(len(p), n * n, 3) for y in rest_frames(car, p.repeat_interleave(n * n), u.repeat(len(p)), v.repeat(len(p))))
            a, b = (12 * n * n / (n * n - 1) * ((w - .5)[:, None] * x).mean(1) for w in (u, v))            # its edges, fitted
            size = car.patch_area[p].to(DT).sqrt()
            off = torch.linalg.norm(x - x.mean(1, keepdim=True) - (u - .5)[:, None] * a[:, None] - (v - .5)[:, None] * b[:, None], dim=-1).amax(1)
            area = torch.linalg.norm(torch.linalg.cross(a, b), dim=-1)
            alike = lambda y: ((y - y[:, :1]).abs().amax((1, 2)) < 1e-6)
            plane[p] = (off < 1e-5 * size) & ((area / size ** 2 - 1).abs() < 1e-4) & alike(nrm) & alike(t)
        car.__dict__["_plane_patches"] = plane
    return car.__dict__["_plane_patches"]


def mesh_patches(car):
    """[NP] bool: the patches of the carrier's meshes."""
    return torch.tensor([s.kind == "mesh" for s in car.specs], dtype=torch.bool, device=car.device)[car.patch_surface]


def reaches(nodes, middles):
    """[n, (4^(L + 1) - 1) / 3]: how far from its centre each element of n patches reaches, level by level: the largest distance to one of its points in
    the tables. nodes [n, 2^L + 1, 2^L + 1, 3], middles [n, 2^L, 2^L, 3]: the points at the nodes of the finest cells and at their centres."""
    n, m = nodes.shape[0], middles.shape[1]
    out, l = [], 0
    while 1 << l <= m:
        k, step = 1 << l, m >> l
        centre = nodes[:, step // 2::step, step // 2::step] if step > 1 else middles
        of = nodes.unfold(1, step + 1, step).unfold(2, step + 1, step), middles.unfold(1, step, step).unfold(2, step, step)
        out.append(torch.stack([torch.linalg.vector_norm(x - centre[..., None, None], dim=3).flatten(3).amax(3) for x in of]).amax(0).view(n, k * k))
        l += 1
    return torch.cat(out, 1)


class Elements:
    """Rest-frame tables of the chart cells of every patch, levels 0 .. L: centre, normal, tangent; cell corners; how far a cell's
    surface reaches from its centre (radius)."""

    def __init__(self, car, L):
        dev, P = car.device, int(car.NP)
        self.L, self.P = L, P
        cen, nor, tan, cor, sha = [], [], [], [], []
        self.ebase, self.cbase = [0], [0]
        profile = self._profiles(car, L)

        # the corner grid of the finest level holds the corners of every level and the centres of all coarser levels
        n = (1 << L) + 1
        g = torch.arange(n, device=dev)
        p = torch.arange(P, device=dev).repeat_interleave(n * n)
        a, b = g.repeat_interleave(n).repeat(P), g.repeat(n).repeat(P)
        grid = [v.view(P, n, n, 3) for v in rest_frames(car, p, a.to(DT) / (n - 1), b.to(DT) / (n - 1))]
        for l in range(L + 1):
            m = 1 << l
            g = torch.arange(m, device=dev)
            p = torch.arange(P, device=dev).repeat_interleave(m * m)
            i, j = g.repeat_interleave(m).repeat(P), g.repeat(m).repeat(P)
            if l < L:
                step = 1 << (L - l)
                x, nrm, t = (v[:, step // 2::step, step // 2::step].reshape(-1, 3) for v in grid)
            else:
                x, nrm, t = rest_frames(car, p, (i.to(DT) + .5) / m, (j.to(DT) + .5) / m)
            sha.append(profile[l][p, i] / m)
            cen.append(x)
            nor.append(nrm)
            tan.append(t)
            self.ebase.append(self.ebase[-1] + len(p))
            cor.append(grid[0][:, ::1 << (L - l), ::1 << (L - l)].reshape(-1, 3))
            self.cbase.append(self.cbase[-1] + P * (m + 1) ** 2)
        self.centre, self.normal, self.tangent, self.corner = (torch.cat(v) for v in (cen, nor, tan, cor))
        self.share = torch.cat(sha)                               # of the patch's area, per element
        reach, m = reaches(grid[0], cen[-1].view(P, 1 << L, 1 << L, 3)), [4 ** l for l in range(L + 1)]
        self.radius = torch.cat([x.reshape(-1) for x in reach.split(m, 1)])
        self.ebase = torch.tensor(self.ebase, device=dev)
        self.cbase = torch.tensor(self.cbase, device=dev)

    @staticmethod
    def _profiles(car, L, sub=16):
        """Per level l: [P, 2^l], the share of each patch's area in each u interval of the level (a chart's area
        density varies along u only). Exactly 2^-l on a chart that is uniform in area; the levels of a weighted chart
        are sums of the finest one, so that an element's share is the sum of its children's."""
        P, dev = int(car.NP), car.device
        out = [torch.full((P, 1 << l), .5 ** l, dtype=DT, device=dev) for l in range(L + 1)]
        if getattr(car, "uniform_measure", True):
            return out
        K = (1 << L) * sub
        p = torch.arange(P, device=dev).repeat_interleave(K)
        q = torch.full((len(p), 4), .5, dtype=DT, device=dev)
        q[:, 0] = ((torch.arange(K, dtype=DT, device=dev) + .5) / K).repeat(P)
        w = car.chart_density(p, q).view(P, 1 << L, sub).sum(-1).clamp_min(0)
        weighted = w.sum(1) > 0
        fine = torch.where(weighted[:, None], w / w.sum(1, keepdim=True).clamp_min(1e-300), out[L])
        fine = torch.where(torch.isclose(w, w[:, :1].expand_as(w), rtol=1e-12, atol=0).all(1)[:, None], out[L], fine)
        out[L] = fine
        for l in range(L - 1, -1, -1):
            out[l] = torch.where(torch.isclose(out[l + 1], out[l + 1][:, :1], rtol=1e-12, atol=0).all(1)[:, None], out[l],
                                 out[l + 1].view(P, 1 << l, 2).sum(-1))
        return out

    def index(self, p, l, i, j):
        return self.ebase[l] + (p << (2 * l)) + (i << l) + j

    def corners(self, p, l, i, j, span=1):
        """Indices [n, (span + 1)^2] of the corner grid of a cell, at level l + log2(span) of the corner table."""
        n = (torch.ones_like(l) << l) + 1
        base = self.cbase[l] + p * n * n
        k = torch.arange(span + 1, device=p.device)
        a, b = (i[:, None] + k[None])[:, :, None], (j[:, None] + k[None])[:, None, :]
        return (base[:, None, None] + a * n[:, None, None] + b).reshape(len(p), -1)

    def box(self, patches):
        """Least and largest coordinates of the finest corners of these patches, in the rest frame."""
        n = (1 << self.L) + 1
        x = self.corner[int(self.cbase[self.L]):int(self.cbase[self.L + 1])].view(self.P, n * n, 3)[patches].reshape(-1, 3)
        return x.amin(0), x.amax(0)


class LinkRelation:
    """The link relation of one carrier; gather / gather_full as Relation; ``update`` after rigid edits."""

    def __init__(self, car, eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2, segments=4, curve=2,
                 chunk=1 << 19, keys=False, tables=None, free=(), fixed=(), ordered=True, angles=False, senders=None,
                 receivers=None, lobe_s=None, lobe_r=None, min_level=0, occluder=False, exposure=None, cover_level=1):
        """free: shape ids of the carrier's free-standing rectangles (they block, like the objects).
        exposure: the Exposure of the carrier's surfaces (coflo.transport.exposure; it may be that of a carrier whose
        patches are the first patches of car). A segment of the visibility test that starts or ends on a covered
        point counts as blocked: the covered part of a patch neither sends nor receives. The receiver element of a
        partially blocked link on a patch with a covered part may be split cover_level levels beyond vis_level: beside
        a resting object the light that arrives changes within a patch.
        occluder: whether the carrier's mesh surfaces block (KernelLinkRelation).
        senders, receivers: shape ids that restrict the relation to links leaving those surfaces / arriving on those
        surfaces (default: every surface); blockers are not restricted.
        fixed: blockers that are not carrier surfaces (the emitting surfaces), as (kind, world-to-unit matrix [4, 4])
        with kind "sphere" (unit sphere), "box" ([-1, 1]^3) or "rect" ([-1, 1]^2 at z = 0); place_fixed moves one.
        Every entry names its receiver element (``cell``) and its sender element (``sender``): level << 16 | i << 8 | j.
        angles: also keep ``ang`` [entries, 6] per entry: centre and half width of the footprint in the receiver bin's
        coordinates (zz, half, pp, half) and the direction's coordinates (zz, pp) in the sender's bin, as the coupling
        of functional states needs them (coflo.transport.link_coupling).
        lobe_s, lobe_r: per surface of car, the solid angle of its response lobe as a fraction of a direction bin (in
        (0, 1]; 1 = a bin or wider, the default), used where the surface is the link's sender / the link's receiver:
        a sender element is split until its solid angle seen from the receiver is below eps x bin x the smaller of the
        two fractions. A narrow lobe passes on the angular detail of what arrives (lobe_r) and sends a state with
        that detail (lobe_s), which one direction per element of a bin's size cannot carry.
        min_level: sender elements are never coarser than this level, whatever their solid angle."""
        t0 = time.perf_counter()
        self.car, self.P, self.NB = car, int(car.NP), int(car.NB)
        self.eps, self.max_level, self.vis_level, self.eps_r, self.max_r = eps, max_level, vis_level, eps_r, max_r
        self.curve, self.chunk, self.keys, self.ordered, self.angles = curve, chunk, keys, ordered, angles
        dev = car.device
        self.min_level, self.r0 = int(min_level), int(r0)
        self.lobe_s, self.lobe_r = (None if v is None else torch.as_tensor(v, dtype=DT, device=dev).clamp(1e-6, 1.)
                                    for v in (lobe_s, lobe_r))
        self.obin = 2 * math.pi / self.NB
        self.surf = car.patch_surface
        self.area = car.patch_area.to(DT)
        self.planar = plane_patches(car)
        self.loose = mesh_patches(car) & ~self.planar
        self.tab = tables or self._tables(max(max_level, vis_level + (int(cover_level) if exposure is not None else 0)))
        self.table_seconds = time.perf_counter() - t0
        g = (torch.arange(segments, dtype=DT, device=dev) + .5) / segments
        fu, fv = (v.reshape(-1) for v in torch.meshgrid(g, g, indexing="ij"))
        perm = torch.tensor([(7 * q + 3) % (segments * segments) for q in range(segments * segments)], device=dev)
        bil = lambda u, v: torch.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), -1)   # corner order of Elements
        self.Wr, self.Ws = bil(fu, fv), bil(fu[perm], fv[perm])
        self.exposure, self._at_r, self._at_s = exposure, (fu, fv), (fu[perm], fv[perm])
        if exposure is not None:
            exposure.update()
            self._seen = exposure.version
        self.cover_level = int(cover_level) if exposure is not None else 0
        self.ring = torch.tensor([0, 1, 3, 2], device=dev)                       # the four corners in cyclic order
        self.convex = [s.kind != "mesh" for s in car.specs]                      # no point of such a surface sees another one
        # blockers: the analytic objects of the carrier, its free-standing rectangles, fixed geometry outside it
        self.blockers = [(s.kind, i) for i, s in enumerate(car.specs) if s.kind in ("sphere", "box")]
        self.blockers += [("rect", car.index[n]) for n in free]
        self.blockers += [(kind, -1 - k) for k, (kind, _) in enumerate(fixed)]
        self.occluder = bool(occluder)
        if occluder:
            self.blockers += [("mesh", i) for i, s in enumerate(car.specs) if s.kind == "mesh"]
        self.mesh_blocker = torch.tensor([kind == "mesh" for kind, _ in self.blockers], dtype=torch.bool, device=dev)
        self.fixed_inv = [torch.as_tensor(m, dtype=DT, device=dev) for _, m in fixed]
        self.times = {}
        self._pose()
        self._clock("pose")
        self._build(senders, receivers, r0)
        self.seconds = time.perf_counter() - t0 - self.table_seconds

    def _tables(self, L):
        return Elements(self.car, L)

    def _build(self, senders, receivers, r0):
        """The root links, their geometry leaves and the entries at the present poses."""
        car, dev = self.car, self.car.device
        n0 = 1 << r0
        g = torch.arange(n0, device=dev)
        rp = torch.arange(self.P, device=dev).repeat_interleave(n0 * n0)
        ri, rj = g.repeat_interleave(n0).repeat(self.P), g.repeat(n0).repeat(self.P)
        a = torch.arange(len(rp), device=dev).repeat_interleave(self.P)
        sp = torch.arange(self.P, device=dev).repeat(len(rp))
        own = self.surf[sp]
        keep = (rp[a] != sp) & ~((self.surf[rp[a]] == own) & torch.tensor(self.convex, device=dev)[own])
        for names, patch in ((senders, sp), (receivers, rp[a])):
            if names is not None:
                allowed = torch.zeros(len(car.specs), dtype=torch.bool, device=dev)
                allowed[[car.index[n] for n in names]] = True
                keep &= allowed[self.surf[patch]]
        a, sp = a[keep], sp[keep]
        zero = torch.zeros_like(sp)
        self.roots = torch.stack((rp[a], torch.full_like(sp, r0), ri[a], rj[a], sp, zero, zero, zero))
        self.leaf = self._refine(self.roots)
        self._clock("geometry")
        n = self.leaf.shape[1]
        self.near = torch.zeros((n, len(self.blockers)), dtype=torch.bool, device=dev)
        self.cache = torch.zeros((n, 8), dtype=DT, device=dev)
        self.ent = self._evaluate(self.leaf, torch.arange(n, device=dev))
        self._clock("entries")
        self._finish()
        self._clock("index")
        self.stats = dict(roots=self.roots.shape[1], leaves=n, entries=len(self.row))

    def _clock(self, name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.times[name] = self.times.get(name, 0.) + now - getattr(self, "_t", now)
        self._t = now

    # ------------------------------------------------------------------------------------------------ poses
    def _pose(self):
        car = self.car
        if not hasattr(self, "_factor"):
            self._factor = torch.tensor([dict(sphere=1., box=math.sqrt(3.), rect=math.sqrt(2.), mesh=math.sqrt(3.))[kind]
                                         for kind, _ in self.blockers], dtype=DT, device=car.device)
            self._mesh_unit = {}                                  # rest frame of a mesh -> the unit box around it
            for kind, i in self.blockers:
                if kind == "mesh":
                    lo, hi = self.tab.box(torch.nonzero(self.surf == i)[:, 0])
                    half = (hi - lo) / 2 * 1.02 + 1e-4            # the surface between the finest corners stays inside
                    unit = torch.eye(4, dtype=DT, device=car.device)
                    unit[:3, :3] = torch.diag(1 / half)
                    unit[:3, 3] = -(lo + hi) / 2 / half
                    self._mesh_unit[i] = unit
        pose = rest_poses(car)
        self.R, self.t = pose[:, :3, :3].contiguous(), pose[:, :3, 3].contiguous()
        self.inv = [self.fixed_inv[-1 - i] if i < 0 else self._mesh_unit[i] @ torch.linalg.inv(pose[i]) if kind == "mesh"
                    else car._matrices[i][1] for kind, i in self.blockers]
        m = torch.linalg.inv(torch.stack(self.inv)) if self.inv else torch.zeros((0, 4, 4), dtype=DT, device=car.device)
        self.bound_c = m[:, :3, 3].contiguous()
        self.bound_r = m[:, :3, :3].norm(dim=1).amax(1) * self._factor if self.inv else self._factor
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

    def patch_frames(self):
        """(centre, normal, tangent, binormal), float64, of every patch at the present poses."""
        zero = torch.zeros(self.P, dtype=torch.long, device=self.car.device)
        return self._points(torch.arange(self.P, device=zero.device), zero, zero, zero, frame=True)

    def _area(self, p, l, i, j):
        """Area of elements: the patch's area times the element's share of it."""
        return self.area[p] * self.tab.share[self.tab.index(p, l, i, j)]

    def _corners(self, p, l, i, j, span=1):
        s = self.surf[p]
        return torch.einsum("nij,nkj->nki", self.R[s], self.tab.corner[self.tab.corners(p, l, i, j, span)]) + self.t[s][:, None]

    def _covered(self, c):
        """[n, segments] bool: the segments of the candidates c that start or end on a covered point; None without
        an exposure or when no candidate touches a patch with a covered part."""
        ex = self.exposure
        if ex is None:
            return None
        ex.update()
        rp, rl, ri, rj, sp, sl, si, sj = c
        P = len(ex.involved)
        touched = lambda p: ex.involved[p.clamp_max(P - 1)] & (p < P)
        m = torch.nonzero(touched(rp) | touched(sp))[:, 0]
        if not len(m):
            return None

        def side(p, l, i, j, at):
            scale = torch.pow(torch.tensor(.5, dtype=DT, device=p.device), l[m].to(DT))[:, None]
            u, v = (i[m][:, None] + at[0][None]) * scale, (j[m][:, None] + at[1][None]) * scale
            return ex.covered(p[m][:, None].expand_as(u), u, v)

        out = torch.zeros((c.shape[1], len(self._at_r[0])), dtype=torch.bool, device=c.device)
        out[m] = side(rp, rl, ri, rj, self._at_r) | side(sp, sl, si, sj, self._at_s)
        return out

    def _vis_levels(self, c):
        """The levels up to which the sender and the receiver of a partially blocked candidate may be split."""
        if not self.cover_level:
            return self.vis_level, self.vis_level
        ex = self.exposure
        ex.update()
        P = len(ex.involved)
        touched = ex.involved[c[0].clamp_max(P - 1)] & (c[0] < P)
        return self.vis_level, self.vis_level + self.cover_level * touched.long()

    # ------------------------------------------------------------------------------------------------ geometry leaves
    def _decide(self, c):
        """One candidate batch -> (is a geometry leaf, split the sender, split the receiver)."""
        rp, rl, ri, rj, sp, sl, si, sj = c
        x, nx = self._points(rp, rl, ri, rj)
        y, ny = self._points(sp, sl, si, sj)
        ar, as_ = self._area(rp, rl, ri, rj), self._area(sp, sl, si, sj)
        d = y - x
        r2 = (d * d).sum(-1)
        # conservative cull: both elements planar and one wholly behind the other's plane
        both = self.planar[rp] & self.planar[sp]
        slope = torch.linalg.norm(torch.linalg.cross(nx, ny), dim=-1)
        behind = both & (((d * nx).sum(-1) + as_.sqrt() * slope <= 1e-9) | (-(d * ny).sum(-1) + ar.sqrt() * slope <= 1e-9))
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        eps = self.eps
        if self.lobe_s is not None:
            eps = eps * self.lobe_s[self.surf[sp]]
        if self.lobe_r is not None:
            eps = torch.minimum(torch.as_tensor(eps, dtype=DT, device=x.device), self.eps * self.lobe_r[self.surf[rp]])
        need_s = ((oh_s > eps * self.obin) | (sl < self.min_level)) & (sl < self.max_level)
        need_r = (oh_r > self.eps_r * self.obin) & (rl < self.max_r)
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
        out = dict(row=[], col=[], coef=[], wx=[], wy=[], wa=[], owner=[], key=[], cell=[], sender=[])
        if self.angles:
            out["ang"] = []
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
                     owner=torch.long, key=torch.long, cell=torch.int32, sender=torch.int32, ang=torch.float32)
        width = dict(wx=4, wy=4, wa=4, ang=6)
        return {k: (torch.cat(v) if v else torch.zeros((0, width[k]) if k in width else (0,), dtype=empty[k], device=dev))
                for k, v in out.items()}

    def _spots(self, p, l, i, j, at):
        """Points of the surface with their frames ([n, segments, 3] each: point, normal, tangent) at the places ``at`` of elements. On a curved patch the
        middle of the cell of the tables that holds the place, two levels under the element where they reach that far."""
        n, S = len(p), len(at[0])
        x, nrm, t = (torch.empty((n, S, 3), dtype=DT, device=p.device) for _ in range(3))
        k = torch.nonzero(self.planar[p])[:, 0]
        if len(k):
            W = torch.stack(((1 - at[0]) * (1 - at[1]), (1 - at[0]) * at[1], at[0] * (1 - at[1]), at[0] * at[1]), -1)
            x[k] = torch.einsum("qk,nkc->nqc", W, self._corners(p[k], l[k], i[k], j[k]))
            _, a, b, _ = self._points(p[k], l[k], i[k], j[k], True)
            nrm[k], t[k] = a[:, None], b[:, None]
        k = torch.nonzero(~self.planar[p])[:, 0]
        if len(k):
            fine = (l[k] + 2).clamp_max(self.tab.L)
            m = (torch.ones_like(fine) << (fine - l[k]))[:, None]
            row = lambda y, f: (y[k][:, None] * m + (f[None] * m).long()).reshape(-1)
            each = lambda y: y[:, None].expand(-1, S).reshape(-1)
            a, b, c, _ = self._points(each(p[k]), each(fine), row(i, at[0]), row(j, at[1]), True)
            x[k], nrm[k], t[k] = (y.view(len(k), S, 3) for y in (a, b, c))
        return x, nrm, t

    def _joined(self, a, b, areas):
        """[n, segments]: the cosines at both ends of segments between spots over the squared distance, with the part of both areas that a segment stands
        for added to that; 0 where the ends do not face each other."""
        d = b[0] - a[0]
        up, down, r2 = (d * a[1]).sum(-1), -(d * b[1]).sum(-1), (d * d).sum(-1)
        w = up * down / (r2 * (r2 + (areas / (d.shape[1] * math.pi))[:, None])).clamp_min(1e-300)
        return torch.where((up > 1e-9) & (down > 1e-9), w, torch.zeros_like(w))

    def _entries(self, c, own, out, first):
        rp, rl, ri, rj, sp, sl, si, sj = c
        x, nx, tx, bx = self._points(rp, rl, ri, rj, True)
        y, ny, ty, by = self._points(sp, sl, si, sj, True)
        ar, as_ = self._area(rp, rl, ri, rj), self._area(sp, sl, si, sj)
        d = y - x
        r2 = (d * d).sum(-1)
        rc, sc = self._corners(rp, rl, ri, rj), self._corners(sp, sl, si, sj)
        reach = lambda corners, at, p, *e: torch.where(self.loose[p], self.tab.radius[self.tab.index(p, *e)], torch.linalg.norm(corners - at[:, None], dim=-1).amax(1))
        rr, rs_ = reach(rc, x, rp, rl, ri, rj), reach(sc, y, sp, sl, si, sj)
        near = self._bundle(x, d, rr, rs_)
        if first:                                                  # the geometry leaves themselves
            self.near[own] = near
            self.cache[own] = torch.cat((x, d, rr[:, None], rs_[:, None]), 1)
        rs, ss = self.surf[rp], self.surf[sp]
        if bool(self.mesh_blocker.any()):
            raise NotImplementedError("mesh blockers: use coflo.transport.links_kernels.KernelLinkRelation")
        near = near & (rs[:, None] != self.block_surface[None]) & (ss[:, None] != self.block_surface[None])
        S = len(self._at_r[0])
        vis = torch.ones((len(rp), S), dtype=torch.bool, device=x.device)          # the segments that pass
        m = torch.nonzero(near.any(1))[:, 0]
        covered = self._covered(c)
        if len(m):
            def ends(corners, W, at, p, *e):
                x = torch.einsum("qk,nkc->nqc", W, corners[m])
                k = torch.nonzero(self.loose[p[m]])[:, 0]
                if len(k):
                    x[k] = self._spots(p[m][k], *(y[m][k] for y in e), at)[0]
                return x
            xs = ends(rc, self.Wr, self._at_r, rp, rl, ri, rj)
            ds = ends(sc, self.Ws, self._at_s, sp, sl, si, sj) - xs
            for b, (kind, _) in enumerate(self.blockers):                  # each blocker on the links that can meet it
                q = torch.nonzero(near[m, b])[:, 0]
                if len(q):
                    vis[m[q]] &= ~segment_hits(kind, self.inv[b], xs[q], ds[q])
        if covered is not None:
            vis &= ~covered
        loose = torch.nonzero(self.loose[rp] | self.loose[sp])[:, 0]               # there the segments give the term
        facing = torch.full((len(rp),), S, device=x.device)                        # those of a link that count
        if len(loose):
            a, b = self._spots(*(y[loose] for y in c[:4]), self._at_r), self._spots(*(y[loose] for y in c[4:]), self._at_s)
            weight = self._joined(a, b, ar[loose] + as_[loose])
            facing[loose] = (weight > 0).sum(1)
            vis[loose] &= weight > 0
            weight = weight * vis[loose]
        tau = vis.to(DT).mean(1)
        oh_s, oh_r = as_ / (r2 + as_ / math.pi), ar / (r2 + ar / math.pi)
        part = (tau > 0) & (vis.sum(1) < facing)
        deep_s, deep_r = self._vis_levels(c)
        can_s, can_r = sl < deep_s, rl < deep_r
        vs = part & can_s & ((oh_s >= oh_r) | ~can_r)
        vr = part & can_r & ~vs
        k = torch.nonzero(~(vs | vr) & (tau > 0))[:, 0]
        if len(k):
            place = torch.full((len(rp),), -1, dtype=torch.long, device=x.device)
            place[loose] = torch.arange(len(loose), device=x.device)
            term, q = torch.zeros(len(rp), dtype=DT, device=x.device), k[place[k] >= 0]
            if len(q):                                                      # the light and the frames of links with a loose element
                w, total = weight[place[q]], weight[place[q]].sum(1)
                mean = lambda e: (w[..., None] * e[0][place[q]]).sum(1) / total[:, None]
                top = (w * (1 - 1e-4 * torch.arange(S, dtype=DT, device=w.device))).argmax(1)
                at = lambda e: e[place[q], top]
                x[q], y[q] = mean(a), mean(b)
                nx[q], tx[q], ny[q], ty[q] = at(a[1]), at(a[2]), at(b[1]), at(b[2])
                bx[q], by[q] = torch.linalg.cross(nx[q], tx[q]), torch.linalg.cross(ny[q], ty[q])
                d[q], tau[q] = y[q] - x[q], 1.
                r2[q] = (d[q] * d[q]).sum(-1)
                term[q] = as_[q] * total / S
            exact = self._solid_angle(x[k], nx[k], sp[k], sl[k], si[k], sj[k], sc[k], ny[k])
            back = torch.nonzero((4 * self.area[sp[k]] < ar[k]) & (oh_r[k] > self.eps_r * self.obin) & (place[k] < 0))[:, 0]
            if len(back):
                q = k[back]
                above = ((d[q] * nx[q]).sum(-1) > 0) | ~self.planar[rp[q]]
                exact[back] = self._solid_angle(y[q], ny[q], rp[q], rl[q], ri[q], rj[q], rc[q], nx[q]) * as_[q] / ar[q] * above
            exact = torch.where(place[k] >= 0, term[k], exact)
            seen = exact > 1e-12
            k, exact = k[seen], exact[seen]
            self._emit(out, c[:, k], own[k], x[k], d[k], r2[k], as_[k], tx[k], bx[k], nx[k], ty[k], by[k], ny[k], tau[k], exact,
                       self.tab.share[self.tab.index(rp[k], rl[k], ri[k], rj[k])])
        kids, kown = [], []
        for mask, receiver in ((vs, False), (vr, True)):
            a, b = self._children(c, mask, receiver, own)
            if a is not None:
                kids.append(a)
                kown.append(b)
        return (torch.cat(kids, 1), torch.cat(kown)) if kids else (None, None)

    def _solid_angle(self, x, nx, p, l, i, j, corners, n):
        """Projected solid angle, at the points x with the normals nx, of the elements (p, l, i, j) with these corners and centre normals n."""
        exact = polygon_projected(nx, corners[:, self.ring] - x[:, None])
        k = torch.nonzero(~self.planar[p])[:, 0]
        if len(k):
            exact[k] = self._curved(p[k], l[k], i[k], j[k], x[k], nx[k], n[k])
        return exact

    def _curved(self, sp, sl, si, sj, x, nx, ny):
        """The same of curved elements: the element's chart cells as flat quadrilaterals, each one counted where it faces
        the point and scaled to the area of the surface it stands for."""
        total = torch.zeros(len(sp), dtype=DT, device=x.device)
        sub = (self.curve - sl).clamp(0, self.tab.L)                  # cells at level ``curve`` (the element itself beyond)
        for s in torch.unique(sub).tolist():
            q = torch.nonzero(sub == s)[:, 0]
            m = 1 << s
            grid = self._corners(sp[q], sl[q] + s, si[q] << s, sj[q] << s, m).view(len(q), m + 1, m + 1, 3) - x[q, None, None]
            acc = torch.zeros(len(q), dtype=DT, device=x.device)
            for a in range(m):
                for b in range(m):
                    cell = self._area(sp[q], sl[q] + s, (si[q] << s) + a, (sj[q] << s) + b)
                    V = torch.stack((grid[:, a, b], grid[:, a + 1, b], grid[:, a + 1, b + 1], grid[:, a, b + 1]), 1)
                    nq = torch.linalg.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1])
                    area = .5 * torch.linalg.norm(nq, dim=-1)
                    nq = nq * torch.sign((nq * ny[q]).sum(-1))[:, None]
                    facing = (V.mean(1) * nq).sum(-1) < 0
                    acc = acc + polygon_projected(nx[q], V) * facing * cell / area.clamp_min(1e-300)
            total[q] = acc
        return total

    def _emit(self, o, c, own, x, d, r2, as_, tx, bx, nx, ty, by, ny, tau, exact, share):
        rp, rl, ri, rj, sp, sl, si, sj = c
        car, NB, nz, nphi = self.car, self.NB, self.car.nz, self.car.nphi
        dev = x.device
        pair = lambda v: torch.stack((1 - v, v), -1)
        proj = car.bin_projected.to(DT)
        ww = d / r2.sqrt().clamp_min(1e-30)[:, None]
        cy = -(ww * ny).sum(-1)
        omega = cy.clamp_min(.05) * as_ / (r2 + as_ / math.pi)                    # footprint size only
        G = exact * tau * share                                                   # times the receiver element's share
        bo, zs, ps, _ = car.direction_coords(-ww, ty, by, ny)
        col = sp * NB + bo
        ux, vx = (ri.to(DT) + .5) * .5 ** rl.to(DT), (rj.to(DT) + .5) * .5 ** rl.to(DT)
        uy, vy = (si.to(DT) + .5) * .5 ** sl.to(DT), (sj.to(DT) + .5) * .5 ** sl.to(DT)
        wx = (pair(ux)[:, :, None] * pair(vx)[:, None, :]).reshape(-1, 4).float()
        wy = (pair(uy)[:, :, None] * pair(vy)[:, None, :]).reshape(-1, 4).float()
        # footprint: a box of the element's solid angle around its direction in the (cos, azimuth) plane; near the
        # normal it reaches around the pole (azimuth_sectors)
        rings = torch.arange(nz, dtype=DT, device=dev)
        z = (ww * nx).sum(-1).clamp(0, 1)
        phf = (torch.atan2((ww * bx).sum(-1), (ww * tx).sum(-1)) + math.pi) / (2 * math.pi)
        sin = torch.sqrt((1 - z * z).clamp_min(0)).clamp_min(.05)
        ap = (omega.sqrt() / 2 / sin / (2 * math.pi)).clamp(max=ap_max(nphi))    # half width in turns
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
        la, kb, fp, ppc, hp = azimuth_sectors(phf, ap, nphi)                     # rows: (leaf, sector)
        f = fz[la] * fp[:, None]                                                 # [rows, nz]
        ie, ir = torch.nonzero(f > 1e-6, as_tuple=True)
        ia = la[ie]
        be = ir * nphi + kb[ie]
        o["row"].append(rp[ia] * NB + be)
        o["col"].append(col[ia])
        o["coef"].append((G[ia] * f[ie, ir] / proj[be]).float())
        o["wx"].append(wx[ia])
        o["wy"].append(wy[ia])
        o["wa"].append((pair(zzc[ia, ir])[:, :, None] * pair(ppc[ie])[:, None, :]).reshape(-1, 4).float())
        if self.angles:
            hz = ((zhi * zhi - zlo * zlo) / (z1 * z1 - z0 * z0) / 2).clamp_min(0)        # half width of the box in zz
            o["ang"].append(torch.stack((zzc[ia, ir], hz[ia, ir], ppc[ie], hp[ie], zs[ia], ps[ia]), -1).float())
        o["owner"].append(own[ia])
        o["cell"].append(((rl[ia] << 16) | (ri[ia] << 8) | rj[ia]).to(torch.int32))      # the receiver element
        o["sender"].append(((sl[ia] << 16) | (si[ia] << 8) | sj[ia]).to(torch.int32))
        if self.keys:                                                            # identity of an entry: its link and bin
            key = rp
            for v, bits in ((rl, 3), (ri, 7), (rj, 7), (sp, 12), (sl, 3), (si, 7), (sj, 7)):
                key = (key << bits) | v
            o["key"].append((key[ia] << 6) | be)

    def _finish(self):
        """Order the entries by receiver patch (gather_full reads ranges of patches); not when ``ordered`` is off.
        ``version`` counts the states of the entries: whoever keeps something made from them compares it."""
        self.version = getattr(self, "version", 0) + 1
        names = ("row", "col", "coef", "wx", "wy", "wa", "cell", "sender") + (("ang",) if self.angles else ())
        if not self.ordered:
            for k in names:
                setattr(self, k, self.ent[k])
            self.first = None
            return
        order = torch.argsort(self.ent["row"] // self.NB, stable=True)
        for k in names:
            setattr(self, k, self.ent[k][order])
        self.first = torch.searchsorted(self.row // self.NB, torch.arange(self.P + 1, device=self.row.device))

    # ------------------------------------------------------------------------------------------------ selective update
    def _reached(self, which, blockers):
        """The leaves of the mask ``which`` whose bundle can meet one of these blockers at its present pose."""
        now = self._bundle(self.cache[:, :3], self.cache[:, 3:6], self.cache[:, 6], self.cache[:, 7], blockers)
        return which & now.any(1)

    def place_fixed(self, k, to_unit):
        """New world-to-unit matrix of blocker k of ``fixed``; the next update() applies it."""
        self.fixed_inv[k] = torch.as_tensor(to_unit, dtype=DT, device=self.car.device)

    def update(self):
        """Bring the relation to the carrier's current poses. Returns counts of what was rebuilt, re-evaluated, kept."""
        t0 = time.perf_counter()
        self.times = {}
        dev = self.car.device
        cover = torch.zeros(self.P, dtype=torch.bool, device=dev)                        # patches with another cover
        if self.exposure is not None:
            self.exposure.update()
            changed = self.exposure.stamp > self._seen
            cover[:len(changed)] = changed
            self._seen = self.exposure.version
        R0, t0_, inv0 = self.R, self.t, self.inv
        self._pose()
        moved = ((self.R != R0).flatten(1).any(1) | (self.t != t0_).any(1))             # per surface
        mb = moved[self.block_surface.clamp_min(0)] & (self.block_surface >= 0)          # moved blockers
        for b, (_, i) in enumerate(self.blockers):
            if i < 0:
                mb[b] = not torch.equal(self.inv[b], inv0[b])
        mb = torch.nonzero(mb)[:, 0]
        if not len(mb) and not bool(moved.any() | cover.any()):                         # the entries hold as they are
            n = self.leaf.shape[1]
            return dict(moved_surfaces=0, leaves=n, leaves_rebuilt=0, leaves_reevaluated=0, leaves_kept=n,
                        entries=len(self.row), entries_kept=len(self.row), entries_new=0)
        leaf, n = self.leaf, self.leaf.shape[1]
        in_block = moved[self.surf[leaf[0]]] | moved[self.surf[leaf[4]]]
        affected = ~in_block & (cover[leaf[0]] | cover[leaf[4]])
        if len(mb):
            affected |= ~in_block & self.near[:, mb].any(1)
            affected |= self._reached(~in_block & ~affected, mb)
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

    def gather_full(self, O, patches, chunk=1 << 20):
        """[len(patches), NB, 3, 16] for some patches in increasing order, not only for neighbouring numbers (the patches of a
        split state that keep no direction, coflo.transport.split_states); ``chunk`` entries at a time."""
        dev, NB, low, high = self.row.device, self.NB, int(patches[0]), int(patches[-1])
        place = None
        if high - low + 1 != len(patches):
            place = torch.full((high - low + 1,), -1, dtype=torch.long, device=dev)
            place[patches - low] = torch.arange(len(patches), device=dev)
        out = torch.zeros((len(patches) * NB, 3, 16), device=dev)
        for first in range(int(self.first[low]), int(self.first[high + 1]), chunk):
            sel = slice(first, min(first + chunk, int(self.first[high + 1])))
            row = self.row[sel].long() - low * NB
            if place is not None:
                at = place[torch.div(row, NB, rounding_mode="floor")]
                k = torch.nonzero(at >= 0)[:, 0]
                sel, row = first + k, at[k] * NB + row[k] % NB
            full = (self.wx[sel][:, :, None] * self.wa[sel][:, None, :]).reshape(-1, 1, 16)
            out.index_add_(0, row, self.radiance(O, sel)[:, :, None] * full)
        return 16 * out.view(len(patches), NB, 3, 16)


def move(car, name, old, new):
    """Rigid edit of one object of the carrier: from rest-to-world pose ``old`` to ``new``."""
    i = car.index[name]
    step = torch.as_tensor(new @ np.linalg.inv(old), dtype=DT, device=car.device)
    car.set_pose(name, step @ car._matrices[i][0])


def same_entries(a, b):
    """Whether two relations of one class hold the same entries, bit for bit (any order)."""
    if len(a.ent["key"]) != len(b.ent["key"]):
        return False, dict(count=(len(a.ent["key"]), len(b.ent["key"])))
    oa, ob = torch.argsort(a.ent["key"]), torch.argsort(b.ent["key"])
    diff = {}
    ours, others = a.ent, b.ent
    for k in ("key", "row", "col", "coef", "cell", "sender") + (("ang",) if "ang" in ours and "ang" in others else ()):
        x, y = ours[k][oa], others[k][ob]
        diff[k] = int((x != y).reshape(len(x), -1).any(1).sum())
    return not any(diff.values()), diff
