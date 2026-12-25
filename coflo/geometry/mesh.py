"""Triangle-mesh surfaces of the surface carrier: object-local patch partition and measure-preserving charts.

A mesh surface is held in its rest frame: the object frame mapped by the object-to-world transform of the
reference pose, so lengths and areas are world lengths and areas. A later rigid edit only changes the rigid
map from the rest frame to the world, so every patch identity and in-patch coordinate is unchanged.

Partition. A patch is the part of the surface whose triangles have one dominant-normal class (the axis of
the largest geometric-normal component and its sign, six classes) inside one cell of a rest-frame grid with
edge ``patch_size``. Triangles are clipped exactly at the cell planes, so a patch does not follow mesh edges
and a triangle of any size is handled. The grid is centred on the bounding box of the mesh, so the partition
is a property of the mesh alone. A surface that scatters on both sides (``two_sided``) gets a second set of
patches for its back side, over the same regions.

Chart. Inside a patch the triangles are graphs over the two axes (a, b) other than the class axis. The
in-patch coordinates are the measure-preserving sweep map

    u = area{x in patch: x_a < a} / area(patch),
    v = (conditional area fraction along b on the section x_a = a),

so (u, v) uniform in [0, 1]^2 is uniform in surface area, as for the analytic primitives. For a patch that
covers its whole cell with one flat layer this is the planar cell chart. For overlapping layers the section
segments are ordered by their midpoints, which keeps the map one-to-one; it is then not continuous across
layers. No triangle or patch count is assumed anywhere: the forward and inverse maps are evaluated directly
over the pieces of one patch.

Chart modes. ``chart="area"`` is the map above. ``chart="linear"`` (WL141) keeps the partition and v, and takes

    u = (a - a_min) / (a_max - a_min)

over the a-extent of the patch. The area measure is then area(patch) * w(u) du dv with the per-patch weight
w(u) = (area per unit a at a(u)) * (a_max - a_min) / area(patch). The map has no square-root singularity where a
patch narrows to a point along a (the area-fraction coordinate has one there), and two patches that span the same
a-interval have the same u on a common section edge. ``density``, ``node_mass`` and ``uniform_u`` give the weight,
the hat-node masses and area-uniform draws; for ``chart="area"`` they are 1, the plain hat volumes and the identity.

Sweep axis. ``sweep="class"`` takes the chart axes (a, b) of the normal class for every patch. ``sweep="tilt"``
(WL141) swaps them per patch so that a is the in-plane axis towards which the mean normal of the patch tilts least. A
patch next to another normal class then meets it along an edge of constant v, with u running along the boundary,
not in a point of the chart; both sides of the boundary sweep along the axis they share.

Sections. A line x_a = a through shared vertices or edges of the pieces meets every part of the patch once
(``_section`` with ``top``): the lattice nodes of a linear chart lie on such lines whenever the mesh is regular.

Normals. A mesh with vertex normals uses the interpolated (shading) normal at each point, a mesh without
them the face normal. The local tangent is the chart axis a of the normal class projected off the normal (it does
not follow the sweep axis of the patch).
"""

from dataclasses import dataclass
import math

import numpy as np
import torch

DT = torch.float64
_PAD = 12                      # polygon vertex capacity: a triangle clipped by six planes has at most nine
_AXES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))      # dominant axis -> (c, a, b)
_OFFSETS = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_TABLE = 16                    # intervals of the coarse area table that starts the inverse sweep


@dataclass(frozen=True, eq=False)
class MeshData:
    """Triangle mesh in its object frame: vertices [V, 3], faces [F, 3], optional vertex normals [V, 3] and optional
    texture coordinates [V, 2] of the asset (used by the atlas partition, coflo.geometry.atlas, and by nothing else)."""

    vertices: object
    faces: object
    normals: object = None
    uv: object = None


# ---------------------------------------------------------------------------------------------- clipping
def _clip(P, cnt, ax, val, above):
    """Keep the part of convex polygons P [m, K, 3] (cnt vertices each) with x[ax] >= val (above) or <= val."""
    m, K, _ = P.shape
    ar = np.arange(K)
    live = ar[None] < cnt[:, None]
    nxt = (ar[None] + 1) % np.maximum(cnt, 1)[:, None]
    with np.errstate(invalid="ignore"):
        d = P[:, :, ax] - val[:, None]
        if not above:
            d = -d
        Q = np.take_along_axis(P, nxt[:, :, None], 1)
        dq = np.take_along_axis(d, nxt, 1)
        keep = live & (d >= 0)
        cross = live & (((d < 0) & (dq > 0)) | ((d > 0) & (dq < 0)))
        t = np.where(cross, d / np.where(cross, d - dq, 1.0), 0.0)
    X = P + (Q - P) * t[:, :, None]
    X[:, :, ax] = np.where(cross, val[:, None], X[:, :, ax])
    out = np.stack((P, X), 2).reshape(m, 2 * K, 3)
    flag = np.stack((keep, cross), 2).reshape(m, 2 * K)
    count = flag.sum(1)
    if count.size and int(count.max()) > K:
        raise RuntimeError("Clipped polygon exceeds the vertex capacity")
    order = np.argsort(~flag, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(out, order[:, :, None], 1), count


def _split(P, cnt, owner, cells, ax, n):
    """Split polygons (grid units) into the unit slabs of axis ax; returns the pieces and their slab index."""
    K = P.shape[1]
    live = np.arange(K)[None] < cnt[:, None]
    c = P[:, :, ax]
    c0 = np.clip(np.floor(np.where(live, c, np.inf).min(1)), 0, n - 1).astype(np.int64)
    c1 = np.clip(np.ceil(np.where(live, c, -np.inf).max(1)) - 1, c0, n - 1).astype(np.int64)
    span = c1 - c0 + 1
    rep = np.repeat(np.arange(len(P)), span)
    slab = c0[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(span) - span, span)
    P, cnt, owner, cells = P[rep], cnt[rep], owner[rep], cells[rep].copy()
    cells[:, ax] = slab
    multi = np.nonzero(span[rep] > 1)[0]
    if len(multi):
        s = slab[multi]
        lower = np.where(s > c0[rep][multi], s.astype(np.float64), -np.inf)
        upper = np.where(s < c1[rep][multi], (s + 1).astype(np.float64), np.inf)
        Pm, cm = _clip(P[multi], cnt[multi], ax, lower, True)
        Pm, cm = _clip(Pm, cm, ax, upper, False)
        P[multi], cnt[multi] = Pm, cm
    ok = cnt >= 3
    return P[ok], cnt[ok], owner[ok], cells[ok]


def partition(X, F, patch_size, chunk=200_000):
    """Clip triangles (rest-frame vertices X [V, 3], faces F [T, 3]) at the cells of the centred grid.

    Returns a dict: pieces [m, 3, 3] (rest frame), parent [m], cell [m, 3], and per triangle its class
    (-1 for a triangle without area), unit normal and area; origin and size of the grid.
    """
    tri = X[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    good = np.isfinite(area) & (area > 0)
    normal = np.zeros_like(cr)
    normal[good] = cr[good] / (2 * area[good])[:, None]
    axis = np.argmax(np.abs(normal), 1)
    cls = np.where(good, 2 * axis + (normal[np.arange(len(F)), axis] > 0), -1).astype(np.int64)
    if not good.any():
        raise ValueError("Mesh has no triangle with area")
    used = tri[good].reshape(-1, 3)
    lo, hi = used.min(0), used.max(0)
    n = np.maximum(1, np.ceil((hi - lo) / patch_size - 1e-9)).astype(np.int64)
    origin = (lo + hi) / 2 - n * patch_size / 2
    pieces, parents, cells = [], [], []
    index = np.nonzero(good)[0]
    for s in range(0, len(index), chunk):
        own = index[s:s + chunk]
        P = np.zeros((len(own), _PAD, 3))
        P[:, :3] = (tri[own] - origin) / patch_size
        cnt = np.full(len(own), 3, np.int64)
        cell = np.zeros((len(own), 3), np.int64)
        for ax in range(3):
            P, cnt, own, cell = _split(P, cnt, own, cell, ax, int(n[ax]))
        for k in range(1, _PAD - 1):
            rows = np.nonzero(cnt > k + 1)[0]
            if not len(rows):
                break
            pieces.append(np.stack((P[rows, 0], P[rows, k], P[rows, k + 1]), 1) * patch_size + origin)
            parents.append(own[rows])
            cells.append(cell[rows])
    return dict(pieces=np.concatenate(pieces), parent=np.concatenate(parents), cell=np.concatenate(cells),
                cls=cls, normal=normal, area=area, origin=origin, cells=n)


def closed(vertices, faces, weld=1e-6):
    """True when every edge of the mesh, after welding vertices closer than ``weld``, is shared by exactly two
    triangles. Vertex splitting at normal or texture seams therefore does not make a closed mesh open."""
    V = np.asarray(vertices, np.float64).reshape(-1, 3)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    _, inverse = np.unique(np.round(V / weld).astype(np.int64), axis=0, return_inverse=True)
    W = np.asarray(inverse).reshape(-1)[F]
    W = W[(W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 2] != W[:, 0])]
    if not len(W):
        return False
    edges = np.sort(np.concatenate((W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]])), 1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(count == 2))


# ---------------------------------------------------------------------------------------------- chart
def _section(ab, a, top=None):
    """Section of triangles (vertices sorted by a: ab [..., 6] = a0, b0, a1, b1, a2, b2) with the line x_a = a.

    Returns (lo, hi, length, below): the b-interval of the section (extrapolated outside the triangle), its
    length (0 outside) and the projected triangle area with x_a below a. A triangle counts on its closed a-range;
    with ``top`` (bool, broadcast against a) it counts on [a0, a2), or on (a0, a2] where top is set, so that a line
    through shared vertices or edges meets every part of the patch once.
    """
    a0, b0, a1, b1, a2, b2 = ab.unbind(-1)
    tiny = 1e-300
    along = lambda x, w: x / torch.where(w > 0, w, torch.ones_like(w))      # an edge that lies on a line of constant a ends where it starts
    long_edge = b0 + (b2 - b0) * along(a - a0, a2 - a0)
    short = torch.where(a < a1, b0 + (b1 - b0) * along(a - a0, a1 - a0), b1 + (b2 - b1) * along(a - a1, a2 - a1))
    lo, hi = torch.minimum(long_edge, short), torch.maximum(long_edge, short)
    if top is None:
        inside = (a >= a0) & (a <= a2)
    else:
        inside = torch.where(top, (a > a0) & (a <= a2), (a >= a0) & (a < a2))
    length = torch.where(inside, hi - lo, torch.zeros_like(lo))
    width = (b1 - (b0 + (b2 - b0) * ((a1 - a0) / (a2 - a0).clamp_min(tiny)))).abs()     # section length at a1
    r1 = (a - a0).clamp_min(0).minimum(a1 - a0) / (a1 - a0).clamp_min(tiny)
    r2 = (a2 - a).clamp_min(0).minimum(a2 - a1) / (a2 - a1).clamp_min(tiny)
    below = 0.5 * width * ((a1 - a0) * r1 * r1 + (a2 - a1) * (1 - r2 * r2))
    return lo, hi, length, below


class MeshChart:
    """Patch partition and charts of one mesh surface in its rest frame."""

    def __init__(self, mesh, reference, patch_size, two_sided=False, device=None, elements=None, chart="area",
                 sweep="class"):
        if chart not in ("area", "linear"):
            raise ValueError(f"Unknown chart mode {chart!r}")
        if sweep not in ("class", "tilt"):
            raise ValueError(f"Unknown sweep rule {sweep!r}")
        self.chart, self.sweep = chart, sweep
        self._masses, self._centres = {}, {}
        self.device = device
        self.patch_size = float(patch_size)
        self.two_sided = bool(two_sided)
        on_gpu = device is not None and torch.device(device).type == "cuda"
        self.elements = elements or ((1 << 22) if on_gpu else (1 << 20))
        M = np.asarray(torch.as_tensor(reference, dtype=DT).reshape(4, 4).cpu())
        V = np.asarray(mesh.vertices, np.float64).reshape(-1, 3)
        F = np.asarray(mesh.faces, np.int64).reshape(-1, 3)
        X = V @ M[:3, :3].T + M[:3, 3]
        part = partition(X, F, self.patch_size)
        self.smooth = mesh.normals is not None
        cls, parent = part["cls"], part["parent"]
        pcls = cls[parent]
        axes = np.array(_AXES)[pcls // 2]                        # [m, 3] = (c, a, b)
        cells = part["cells"]
        code = ((pcls * cells[0] + part["cell"][:, 0]) * cells[1] + part["cell"][:, 1]) * cells[2] + part["cell"][:, 2]
        if sweep == "tilt":
            # sweep along the in-plane axis towards which the patch tilts least: the patch then meets the neighbouring
            # normal class along a chart edge of constant v, not in a point
            pc = part["pieces"]
            w3 = 0.5 * np.linalg.norm(np.cross(pc[:, 1] - pc[:, 0], pc[:, 2] - pc[:, 0]), axis=1)
            _, first = np.unique(code, return_inverse=True)
            first = np.asarray(first).reshape(-1)
            mean = np.stack([np.bincount(first, weights=w3 * part["normal"][parent][:, k]) for k in range(3)], 1)[first]
            ta = np.abs(np.take_along_axis(mean, axes[:, 1:2], 1)[:, 0])
            tb = np.abs(np.take_along_axis(mean, axes[:, 2:3], 1)[:, 0])
            swap = ta - tb > 1e-9 * np.linalg.norm(mean, axis=1)
            axes = np.where(swap[:, None], axes[:, [0, 2, 1]], axes)
        pa = np.take_along_axis(part["pieces"], axes[:, None, 1:2].repeat(3, 1), 2)[:, :, 0]
        pb = np.take_along_axis(part["pieces"], axes[:, None, 2:3].repeat(3, 1), 2)[:, :, 0]
        order = np.argsort(pa, axis=1, kind="stable")
        pa, pb = np.take_along_axis(pa, order, 1), np.take_along_axis(pb, order, 1)
        projected = 0.5 * np.abs((pa[:, 1] - pa[:, 0]) * (pb[:, 2] - pb[:, 0])
                                 - (pa[:, 2] - pa[:, 0]) * (pb[:, 1] - pb[:, 0]))
        nrm = part["normal"][parent]
        nc = np.take_along_axis(nrm, axes[:, 0:1], 1)[:, 0]
        na = np.take_along_axis(nrm, axes[:, 1:2], 1)[:, 0]
        nb = np.take_along_axis(nrm, axes[:, 2:3], 1)[:, 0]
        rho = 1.0 / np.abs(nc)
        keep = projected * rho > 1e-12 * self.patch_size ** 2
        self.dropped_area = float((projected * rho)[~keep].sum())
        ref = X[F[parent, 0]]                                    # a point of the parent plane
        plane = np.stack((np.take_along_axis(ref, axes[:, 1:2], 1)[:, 0], np.take_along_axis(ref, axes[:, 2:3], 1)[:, 0],
                          np.take_along_axis(ref, axes[:, 0:1], 1)[:, 0], -na / nc, -nb / nc), 1)
        if self.smooth:
            N = np.asarray(mesh.normals, np.float64).reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
            # barycentric coordinates of the (sorted) piece vertices in the parent triangle, from the projection
            q = X[F[parent]]
            qa = np.take_along_axis(q, axes[:, None, 1:2].repeat(3, 1), 2)[:, :, 0]
            qb = np.take_along_axis(q, axes[:, None, 2:3].repeat(3, 1), 2)[:, :, 0]
            det = (qa[:, 1] - qa[:, 0]) * (qb[:, 2] - qb[:, 0]) - (qa[:, 2] - qa[:, 0]) * (qb[:, 1] - qb[:, 0])
            da, db = pa - qa[:, 0:1], pb - qb[:, 0:1]
            w1 = (da * (qb[:, 2] - qb[:, 0])[:, None] - (qa[:, 2] - qa[:, 0])[:, None] * db) / det[:, None]
            w2 = ((qa[:, 1] - qa[:, 0])[:, None] * db - da * (qb[:, 1] - qb[:, 0])[:, None]) / det[:, None]
            w = np.stack((1 - w1 - w2, w1, w2), 2)                # [m, piece vertex, parent vertex]
            normals = np.einsum("mkv,mvx->mkx", w, N[F[parent]])  # unnormalised: linear over the parent
        else:
            normals = nrm
        code, pa, pb, rho, plane, parent, normals, projected, pcls, axes = (
            x[keep] for x in (code, pa, pb, rho, plane, parent, normals, projected, pcls, axes))
        if not len(code):
            raise ValueError("Mesh has no piece with area")
        keys, inverse = np.unique(code, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        order = np.argsort(inverse, kind="stable")
        code, pa, pb, rho, plane, parent, normals, projected, pcls, axes, inverse = (
            x[order] for x in (code, pa, pb, rho, plane, parent, normals, projected, pcls, axes, inverse))
        count = np.bincount(inverse, minlength=len(keys))
        offset = np.concatenate(([0], np.cumsum(count)[:-1]))
        area = np.bincount(inverse, weights=projected * rho, minlength=len(keys))
        self.G = len(keys)
        self.NP = self.G * (2 if self.two_sided else 1)
        self.origin = part["origin"]
        self.cells = cells
        self.triangles = int(len(F))
        self.pieces = int(len(code))
        self.mesh_area = float(part["area"][cls >= 0].sum())
        t = lambda x, dtype=DT: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
        self.keys = t(keys, torch.long)
        self.p_cls = t(pcls[offset], torch.long)
        self.p_axes, self.t_axes = t(axes[offset], torch.long), t(axes, torch.long)      # (c, a, b) of patches, pieces
        self.p_off, self.p_cnt = t(offset, torch.long), t(count, torch.long)
        self.patch_area = t(area)
        self.t_ab = t(np.stack((pa[:, 0], pb[:, 0], pa[:, 1], pb[:, 1], pa[:, 2], pb[:, 2]), 1))
        self.t_rho, self.t_plane = t(rho), t(plane)
        self.t_parent = t(parent, torch.long)
        self.t_normal = t(normals)
        self.tri_cls = t(cls, torch.long)
        self._axes = torch.tensor(_AXES, dtype=torch.long, device=device)
        self._origin = t(self.origin)
        self._cells = t(cells, torch.long)
        self._offsets = torch.tensor(_OFFSETS, dtype=torch.long, device=device)
        amin = np.minimum.reduceat(pa[:, 0], offset)
        amax = np.maximum.reduceat(pa[:, 2], offset)
        self.p_amin, self.p_amax = t(amin), t(amax)
        weight = projected * rho
        ax = axes
        centre2 = np.stack((pa.mean(1), pb.mean(1)), 1)
        centre_c = plane[:, 2] + plane[:, 3] * (centre2[:, 0] - plane[:, 0]) + plane[:, 4] * (centre2[:, 1] - plane[:, 1])
        centre = np.zeros((len(code), 3))
        np.put_along_axis(centre, ax[:, 1:2], centre2[:, 0:1], 1)
        np.put_along_axis(centre, ax[:, 2:3], centre2[:, 1:2], 1)
        np.put_along_axis(centre, ax[:, 0:1], centre_c[:, None], 1)
        self.p_centre = t(np.stack([np.bincount(inverse, weights=weight * centre[:, k], minlength=self.G)
                                    for k in range(3)], 1) / area[:, None])
        self.fallbacks = 0
        self._strips()
        self.p_table = self._table()

    # ------------------------------------------------------------------ batching over the pieces of patches
    def _strips(self):
        """List the pieces of every patch by strips of its sweep parameter a.

        A line of constant a meets only the pieces whose a-range holds a, a small share of a patch with many
        pieces. Each patch is cut into equal strips of a, and each strip lists (in piece order) the pieces whose
        a-range touches it, with a small margin; ``_batches(g, a)`` then hands out the list of the strip of a
        in place of the whole patch. The number of strips of a patch is two over the mean share of its a-range
        that a piece covers, so that the lists hold about three entries a piece."""
        self.b_piece = None
        dev = self.p_cnt.device
        if int(self.p_cnt.sum()) != self.pieces or bool((self.p_off != torch.cumsum(self.p_cnt, 0) - self.p_cnt).any()):
            return                                           # pieces not stored patch by patch
        g = torch.repeat_interleave(torch.arange(len(self.p_cnt), device=dev), self.p_cnt)
        a0, a2 = self.t_ab[:, 0], self.t_ab[:, 4]
        width = self.p_amax - self.p_amin
        share = ((a2 - a0) / width[g].clamp_min(1e-300)).clamp(0, 1)
        mean = torch.zeros(len(width), dtype=DT, device=dev).index_add_(0, g, share) / self.p_cnt.clamp_min(1)
        n = torch.ceil(2 / mean.clamp_min(1e-9)).clamp_max(1 << 20).long()
        self.b_n = torch.where(width > 0, torch.minimum(n, self.p_cnt), torch.ones_like(n)).clamp_min(1)
        self.b_base = torch.cumsum(self.b_n, 0) - self.b_n
        pad = 1e-9 * width[g]
        first, last = self._strip(g, a0 - pad), self._strip(g, a2 + pad)
        span = last - first + 1
        rep = torch.repeat_interleave(torch.arange(self.pieces, device=dev), span)
        k = torch.arange(len(rep), device=dev) - torch.repeat_interleave(torch.cumsum(span, 0) - span, span)
        strip = self.b_base[g[rep]] + first[rep] + k
        order = torch.sort(strip, stable=True).indices       # piece order kept inside a strip
        self.b_cnt = torch.bincount(strip, minlength=int(self.b_n.sum()))
        self.b_off = torch.cumsum(self.b_cnt, 0) - self.b_cnt
        self.b_piece = rep[order]

    def _strip(self, g, a):
        """Strip of the sweep parameter a in patches g (index inside the patch)."""
        n = self.b_n[g]
        f = torch.nan_to_num((a - self.p_amin[g]) / (self.p_amax[g] - self.p_amin[g]).clamp_min(1e-300), nan=0.).clamp(0, 1)
        return torch.minimum(torch.floor(f * n).long(), n - 1)

    def _batches(self, g, a=None):
        """Yield (rows, piece index [m, T], live [m, T], positions [T]) with a bounded number of elements per batch.

        The lists are all pieces of the patches g; with ``a`` they are the pieces of the strip of a in each
        patch (see ``_strips``): every piece that the line of constant a meets, in the same order, and others
        beside it. A caller that needs a piece the line does not meet has to ask again without ``a``."""
        strip = a is not None and self.b_piece is not None
        if strip:
            s = self.b_base[g] + self._strip(g, a)
            off, cnt, total = self.b_off[s], self.b_cnt[s], len(self.b_piece)
        else:
            off, cnt, total = self.p_off[g], self.p_cnt[g], self.pieces
        level = torch.ceil(torch.log2(cnt.clamp_min(1).to(DT))).long()
        for k in torch.unique(level).tolist():
            rows = torch.nonzero(level == k)[:, 0]
            T = max(1, int(cnt[rows].max()))
            ar = torch.arange(T, device=g.device)
            step = max(1, self.elements // T)
            for s in range(0, len(rows), step):
                r = rows[s:s + step]
                idx = (off[r][:, None] + ar[None]).clamp_max(total - 1)
                if strip:
                    idx = self.b_piece[idx]
                yield r, idx, ar[None] < cnt[r][:, None], ar

    def _at(self, g, u):
        """The sweep parameter a at the share u of the way through the patches g, their ends taken a billionth inside: a patch may end in a
        row of vertices that lie on one line but for rounding, where the line through the outermost meets that vertex alone, or nothing."""
        return self.p_amin[g] + u.clamp(1e-9, 1 - 1e-9) * (self.p_amax[g] - self.p_amin[g])

    def _table(self):
        """Area below a at uniform nodes of every patch: starts the inverse sweep."""
        g = torch.arange(self.G, device=self.device).repeat_interleave(_TABLE + 1)
        f = torch.arange(_TABLE + 1, dtype=DT, device=self.device).repeat(self.G) / _TABLE
        a = self._at(g, f)
        out = torch.zeros(len(g), dtype=DT, device=self.device)
        for r, idx, live, _ in self._batches(g):
            _, _, _, below = _section(self.t_ab[idx], a[r][:, None])
            out[r] = (self.t_rho[idx] * below * live).sum(1)
        out = out.view(self.G, _TABLE + 1)
        out[:, 0], out[:, -1] = 0, self.patch_area
        return torch.cummax(out, 1).values

    def _coords(self, x, g):
        ax = self.p_axes[g]
        return x.gather(1, ax[:, 1:2]), x.gather(1, ax[:, 2:3]), x.gather(1, ax[:, 0:1])

    # ------------------------------------------------------------------ forward map
    def _evaluate(self, x, g, prim):
        """Chart coordinates of points x in candidate patches g: (penalty, piece, u, v).

        penalty is the distance of the point from the chosen piece: among the pieces of the hit triangle when
        prim is given, otherwise among all pieces of the patch (distance in the chart plane and from the
        triangle plane)."""
        m = len(g)
        pen = torch.full((m,), math.inf, dtype=DT, device=x.device)
        piece = torch.zeros(m, dtype=torch.long, device=x.device)
        u, v = torch.zeros(m, dtype=DT, device=x.device), torch.zeros(m, dtype=DT, device=x.device)
        xa, xb, xc = self._coords(x, g)
        for r, idx, live, ar in self._batches(g):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            a, b = xa[r], xb[r]
            lo, hi, length, below = _section(ab, a, a >= self.p_amax[g[r]][:, None])
            lam = rho * length * live
            total = lam.sum(1)
            d = torch.maximum(torch.maximum(ab[..., 0] - a, a - ab[..., 4]), torch.maximum(lo - b, b - hi)).clamp_min(0)
            d = d + ((length <= 0) & (lo < hi)) * 1e-30      # on a shared edge: the piece that counts in the section
            if prim is None:
                pl = self.t_plane[idx]
                d = torch.maximum(d, (xc[r] - (pl[..., 2] + pl[..., 3] * (a - pl[..., 0]) + pl[..., 4] * (b - pl[..., 1]))).abs())
                d = torch.where(live, d, torch.full_like(d, math.inf))
            else:
                d = torch.where(live & (self.t_parent[idx] == prim[r][:, None]), d, torch.full_like(d, math.inf))
            best, j = d.min(1)
            jj = j[:, None]
            mid = 0.5 * (lo + hi)
            mid_j = mid.gather(1, jj)
            before = (lam * ((mid < mid_j) | ((mid == mid_j) & (ar[None] < jj)))).sum(1)
            lo_j, hi_j = lo.gather(1, jj)[:, 0], hi.gather(1, jj)[:, 0]
            inner = rho.gather(1, jj)[:, 0] * (b[:, 0] - lo_j).clamp_min(0).minimum(hi_j - lo_j)
            pen[r], piece[r] = best, idx.gather(1, jj)[:, 0]
            if self.chart == "linear":
                lo_a, hi_a = self.p_amin[g[r]], self.p_amax[g[r]]
                u[r] = ((a[:, 0] - lo_a) / (hi_a - lo_a).clamp_min(1e-300)).clamp(0, 1)
            else:
                u[r] = ((rho * below * live).sum(1) / self.patch_area[g[r]]).clamp(0, 1)
            v[r] = torch.where(total > 0, (before + inner) / total.clamp_min(1e-300), torch.full_like(total, 0.5)).clamp(0, 1)
        return pen, piece, u, v

    def _lookup(self, cls, cell):
        cell = torch.minimum(cell.clamp_min(0), self._cells - 1)
        code = ((cls * self._cells[0] + cell[:, 0]) * self._cells[1] + cell[:, 1]) * self._cells[2] + cell[:, 2]
        pos = torch.searchsorted(self.keys, code).clamp_max(self.G - 1)
        return pos, self.keys[pos] == code

    def _normal(self, piece, x):
        """Unit normal on the front side and unit geometric normal at points of the given pieces (rest frame)."""
        cls = self.tri_cls[self.t_parent[piece]]
        ax = self.t_axes[piece]
        pl = self.t_plane[piece]
        sign = (2 * (cls % 2) - 1).to(DT)
        geo = torch.zeros_like(x)
        geo.scatter_(1, ax[:, 0:1], sign[:, None])
        geo.scatter_(1, ax[:, 1:2], (-pl[:, 3] * sign)[:, None])
        geo.scatter_(1, ax[:, 2:3], (-pl[:, 4] * sign)[:, None])
        geo = geo / torch.linalg.norm(geo, dim=-1, keepdim=True)
        if not self.smooth:
            return self.t_normal[piece], geo
        ab = self.t_ab[piece]
        a, b = x.gather(1, ax[:, 1:2])[:, 0], x.gather(1, ax[:, 2:3])[:, 0]
        det = (ab[:, 2] - ab[:, 0]) * (ab[:, 5] - ab[:, 1]) - (ab[:, 4] - ab[:, 0]) * (ab[:, 3] - ab[:, 1])
        w1 = ((a - ab[:, 0]) * (ab[:, 5] - ab[:, 1]) - (ab[:, 4] - ab[:, 0]) * (b - ab[:, 1])) / det
        w2 = ((ab[:, 2] - ab[:, 0]) * (b - ab[:, 1]) - (a - ab[:, 0]) * (ab[:, 3] - ab[:, 1])) / det
        nv = self.t_normal[piece]
        n = nv[:, 0] * (1 - w1 - w2)[:, None] + nv[:, 1] * w1[:, None] + nv[:, 2] * w2[:, None]
        length = torch.linalg.norm(n, dim=-1, keepdim=True)
        bad = ~torch.isfinite(length[:, 0]) | (length[:, 0] < 1e-12)
        return torch.where(bad[:, None], geo, n / length.clamp_min(1e-30)), geo

    def _frame(self, piece, x, back):
        """(tangent, normal) of the addressed side at points of the given pieces (rest frame)."""
        n, _ = self._normal(piece, x)
        ax = self._axes[self.tri_cls[self.t_parent[piece]] // 2]
        ea = torch.zeros_like(x).scatter_(1, ax[:, 1:2], 1.0)
        eb = torch.zeros_like(x).scatter_(1, ax[:, 2:3], 1.0)
        t = ea - n * (ea * n).sum(-1, keepdim=True)
        t2 = eb - n * (eb * n).sum(-1, keepdim=True)
        t = torch.where(torch.linalg.norm(t, dim=-1, keepdim=True) < 1e-6, t2, t)
        t = t / torch.linalg.norm(t, dim=-1, keepdim=True)
        n = torch.where(back[:, None], -n, n)
        return t, n

    def locate(self, x, w=None, prim=None, patch=None, tolerance=1e-3):
        """Rest-frame surface points -> (patch, u, v, tangent, normal).

        w: direction away from the surface on the addressed side; it selects the back-side patch of a
        two-sided surface (front when absent). The side is the sign of w against the local (shading) normal,
        the same rule by which a two-sided material picks its side. prim: triangle index of each hit; it makes the lookup direct.
        patch: known patch of each point (as returned by ``points``)."""
        n_pts = len(x)
        device = x.device
        best = torch.full((n_pts,), math.inf, dtype=DT, device=device)
        piece = torch.zeros(n_pts, dtype=torch.long, device=device)
        g = torch.zeros(n_pts, dtype=torch.long, device=device)
        u, v = torch.zeros(n_pts, dtype=DT, device=device), torch.zeros(n_pts, dtype=DT, device=device)

        def attempt(rows, cand, prim_rows):
            pen, pc, uu, vv = self._evaluate(x[rows], cand, prim_rows)
            better = pen < best[rows]
            sel = rows[better]
            best[sel], piece[sel], g[sel], u[sel], v[sel] = pen[better], pc[better], cand[better], uu[better], vv[better]

        limit = tolerance * self.patch_size
        if patch is not None:
            attempt(torch.arange(n_pts, device=device), patch % self.G, None)
        else:
            cell = torch.floor((x - self._origin) / self.patch_size).long()
            known = None if prim is None else self.tri_cls[prim.clamp(0, len(self.tri_cls) - 1)]
            classes = (None,) if prim is not None else range(6)
            for off in self._offsets:
                rows = torch.nonzero(best > limit)[:, 0]        # without prim every class of the cell competes
                if not len(rows):
                    break
                for c in classes:
                    cls = known[rows] if c is None else torch.full((len(rows),), c, dtype=torch.long, device=device)
                    ok = cls >= 0
                    pos, found = self._lookup(cls.clamp_min(0), cell[rows] + off)
                    ok &= found
                    if bool(ok.any()):
                        attempt(rows[ok], pos[ok], None if prim is None else prim[rows[ok]])
            rows = torch.nonzero(~torch.isfinite(best))[:, 0]
            if len(rows):                       # no patch of that class near the point: nearest patch
                self.fallbacks += len(rows)
                near = torch.cat([torch.cdist(x[rows[s:s + 4096]], self.p_centre).argmin(1)
                                  for s in range(0, len(rows), 4096)])
                attempt(rows, near, None)
        back = torch.zeros(n_pts, dtype=torch.bool, device=device)
        if self.two_sided:
            if patch is not None:
                back = patch >= self.G
            elif w is not None:                 # the side is decided in the frame that the response uses
                back = (self._normal(piece, x)[0] * w).sum(-1) < 0
        t, n = self._frame(piece, x, back)
        return g + back * self.G, u, v, t, n

    # ------------------------------------------------------------------ area weight of the chart
    def _sweep(self, g, target, iterations=60):
        """Chart axis value a with area(patch below a) = target, for patches g (safeguarded Newton iteration)."""
        area = self.patch_area[g]
        table = self.p_table[g]
        k = (torch.searchsorted(table, target[:, None], right=True)[:, 0] - 1).clamp(0, _TABLE - 1)
        step = (self.p_amax[g] - self.p_amin[g]) / _TABLE
        lo_a = self.p_amin[g] + step * k
        hi_a = lo_a + step
        f0, f1 = table.gather(1, k[:, None])[:, 0], table.gather(1, k[:, None] + 1)[:, 0]
        a = lo_a + step * ((target - f0) / (f1 - f0).clamp_min(1e-300)).clamp(0, 1)
        for r, idx, live, _ in self._batches(g):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            ar_, lo_r, hi_r, tg, tol = a[r], lo_a[r], hi_a[r], target[r], 1e-14 * area[r]
            for _ in range(iterations):
                _, _, length, below = _section(ab, ar_[:, None])
                err = (rho * below * live).sum(1) - tg
                done = err.abs() <= tol
                if bool(done.all()):
                    break
                slope = (rho * length * live).sum(1)
                hi_r = torch.where(err > 0, ar_, hi_r)
                lo_r = torch.where(err <= 0, ar_, lo_r)
                newton = ar_ - err / slope.clamp_min(1e-300)
                ok = (slope > 0) & (newton > lo_r) & (newton < hi_r)
                ar_ = torch.where(done, ar_, torch.where(ok, newton, 0.5 * (lo_r + hi_r)))
            a[r] = ar_
        return a

    def _below(self, g, a):
        """(area of patch g below a, area per unit a at a)."""
        below = torch.zeros(len(g), dtype=DT, device=g.device)
        slope = torch.zeros(len(g), dtype=DT, device=g.device)
        for r, idx, live, _ in self._batches(g):
            _, _, length, b = _section(self.t_ab[idx], a[r][:, None], (a[r] >= self.p_amax[g[r]])[:, None])
            below[r] = (self.t_rho[idx] * b * live).sum(1)
            slope[r] = (self.t_rho[idx] * length * live).sum(1)
        return below, slope

    def _slope(self, g, a):
        """Area of patch g per unit a at a: the second value of ``_below``, from the pieces of the strip of a."""
        slope = torch.zeros(len(g), dtype=DT, device=g.device)
        for r, idx, live, _ in self._batches(g, a):
            _, _, length, _ = _section(self.t_ab[idx], a[r][:, None], (a[r] >= self.p_amax[g[r]])[:, None])
            slope[r] = (self.t_rho[idx] * length * live).sum(1)
        return slope

    def density(self, patch, u):
        """Area density of the chart relative to uniform: the area element is area(patch) * density du dv."""
        if self.chart == "area":
            return torch.ones(len(patch), dtype=DT, device=patch.device)
        g = patch % self.G
        span = self.p_amax[g] - self.p_amin[g]
        return self._slope(g, self._at(g, u)) * span / self.patch_area[g]

    def uniform_u(self, patch, r):
        """Chart coordinate u of an area-uniform draw r in [0, 1] (the identity for the area chart)."""
        if self.chart == "area":
            return r
        g = patch % self.G
        a = self._sweep(g, r.clamp(0, 1) * self.patch_area[g])
        return ((a - self.p_amin[g]) / (self.p_amax[g] - self.p_amin[g]).clamp_min(1e-300)).clamp(0, 1)

    def node_mass(self, size, sub=32):
        """[G, size] masses of the u hat nodes of a lattice axis with ``size`` nodes: the integrals of the hats against
        the area weight of the chart. Every row sums to one. For the area chart they are the plain hat volumes."""
        if size not in self._masses:
            n = (size - 1) * sub
            edges = torch.arange(n + 1, dtype=DT, device=self.device) / n
            mid = 0.5 * (edges[1:] + edges[:-1]) * (size - 1)
            hat = (1 - (mid[None, :] - torch.arange(size, dtype=DT, device=self.device)[:, None]).abs()).clamp_min(0)   # [size, n]
            if self.chart == "area":
                mass = (hat.sum(1) / n).expand(self.G, size).clone()
            else:
                g = torch.arange(self.G, device=self.device).repeat_interleave(n + 1)
                a = self._at(g, edges.repeat(self.G))
                below, _ = self._below(g, a)
                below = below.view(self.G, n + 1)
                below[:, 0], below[:, -1] = 0, self.patch_area
                step = torch.cummax(below, 1).values.diff(dim=1) / self.patch_area[:, None]
                mass = step @ hat.T
            nodes = torch.arange(size, dtype=DT, device=self.device)[:, None]
            ends = (1 - (edges[None, :] * (size - 1) - nodes).abs()).clamp_min(0) * edges[None, :]
            moment = (ends[:, :-1] + 4 * hat * mid[None, :] / (size - 1) + ends[:, 1:]) / 6      # Simpson: exact per interval
            if self.chart == "area":
                centre = (moment.sum(1) / hat.sum(1)).expand(self.G, size).clone()
            else:
                centre = (step @ moment.T) / mass.clamp_min(1e-300)
            self._masses[size] = mass / mass.sum(1, keepdim=True)
            self._centres[size] = centre
        return self._masses[size]

    def node_centroid(self, size):
        """[G, size] u coordinates of the centroids of the u hat nodes under the area weight of the chart: where a
        lumped node value (moment over node mass) estimates the field to second order."""
        self.node_mass(size)
        return self._centres[size]

    # ------------------------------------------------------------------ inverse map
    def points(self, patch, u, v):
        """(patch, u, v) -> rest-frame (point, tangent, normal)."""
        device = patch.device
        g = patch % self.G
        back = patch >= self.G
        if self.chart == "linear":
            a = self._at(g, u)
        else:
            a = self._sweep(g, u.clamp(0, 1) * self.patch_area[g])
        x = torch.zeros((len(patch), 3), dtype=DT, device=device)
        piece = torch.zeros(len(patch), dtype=torch.long, device=device)
        ax = self.p_axes[g]
        for r, idx, live, ar in self._batches(g):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            ar_ = a[r]
            lo, hi, length, _ = _section(ab, ar_[:, None], (ar_ >= self.p_amax[g[r]])[:, None])
            lam = rho * length * live
            valid = lam > 0
            mid = torch.where(valid, 0.5 * (lo + hi), torch.full_like(lo, math.inf))
            order = torch.sort(mid, dim=1, stable=True).indices
            lam_s = lam.gather(1, order)
            cum = torch.cumsum(lam_s, 1)
            t = v[r].clamp(0, 1) * cum[:, -1]
            count = valid.sum(1)
            kk = torch.searchsorted(cum, t[:, None], right=True)[:, 0].minimum(count - 1).clamp_min(0)
            j = order.gather(1, kk[:, None])
            previous = (cum.gather(1, kk[:, None]) - lam_s.gather(1, kk[:, None]))[:, 0]
            lo_j, hi_j, rho_j = lo.gather(1, j)[:, 0], hi.gather(1, j)[:, 0], rho.gather(1, j)[:, 0]
            b = lo_j + ((t - previous) / rho_j).clamp_min(0).minimum(hi_j - lo_j)
            empty = count == 0                       # the line x_a = a meets no piece: nearest piece in a
            if bool(empty.any()):
                gap = torch.maximum(ab[..., 0] - ar_[:, None], ar_[:, None] - ab[..., 4])
                gap = torch.where(live, gap, torch.full_like(gap, math.inf))
                je = gap.argmin(1, keepdim=True)
                j = torch.where(empty[:, None], je, j)
                ae = torch.minimum(torch.maximum(ar_, ab[..., 0].gather(1, je)[:, 0]), ab[..., 4].gather(1, je)[:, 0])
                ar_ = torch.where(empty, ae, ar_)
                lo_e, hi_e, _, _ = _section(ab.gather(1, je[:, :, None].expand(-1, -1, 6))[:, 0], ar_)
                b = torch.where(empty, 0.5 * (lo_e + hi_e), b)
            pj = idx.gather(1, j)[:, 0]
            pl = self.t_plane[pj]
            c = pl[:, 2] + pl[:, 3] * (ar_ - pl[:, 0]) + pl[:, 4] * (b - pl[:, 1])
            xr = torch.zeros((len(r), 3), dtype=DT, device=device)
            xr.scatter_(1, ax[r][:, 1:2], ar_[:, None])
            xr.scatter_(1, ax[r][:, 2:3], b[:, None])
            xr.scatter_(1, ax[r][:, 0:1], c[:, None])
            x[r], piece[r] = xr, pj
        t, n = self._frame(piece, x, back)
        return x, t, n

    def parent(self, patch, u, v):
        """Triangle index of the points (patch, u, v): the prim index a ray hit there reports."""
        x, _, _ = self.points(patch, u, v)
        best = torch.full((len(patch),), math.inf, dtype=DT, device=patch.device)
        out = torch.zeros(len(patch), dtype=torch.long, device=patch.device)
        g = patch % self.G
        xa, xb, xc = self._coords(x, g)
        for r, idx, live, _ in self._batches(g):
            ab = self.t_ab[idx]
            lo, hi, _, _ = _section(ab, xa[r])
            pl = self.t_plane[idx]
            d = torch.maximum(torch.maximum(ab[..., 0] - xa[r], xa[r] - ab[..., 4]), torch.maximum(lo - xb[r], xb[r] - hi)).clamp_min(0)
            d = torch.maximum(d, (xc[r] - (pl[..., 2] + pl[..., 3] * (xa[r] - pl[..., 0]) + pl[..., 4] * (xb[r] - pl[..., 1]))).abs())
            d = torch.where(live, d, torch.full_like(d, math.inf))
            value, j = d.min(1)
            best[r], out[r] = value, self.t_parent[idx.gather(1, j[:, None])[:, 0]]
        return out

    def summary(self):
        area = self.patch_area
        count = self.p_cnt
        return dict(triangles=self.triangles, pieces=self.pieces, patches_per_side=self.G, sides=2 if self.two_sided else 1,
                    mesh_area=self.mesh_area, patch_area_sum=float(area.sum()), dropped_area=self.dropped_area,
                    cells=[int(c) for c in self.cells], smooth=self.smooth,
                    patch_area_min=float(area.min()), patch_area_median=float(area.median()), patch_area_max=float(area.max()),
                    pieces_per_patch_median=float(count.to(DT).median()), pieces_per_patch_max=int(count.max()))
