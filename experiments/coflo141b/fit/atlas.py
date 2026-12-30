"""UV-informed surface atlas of a triangle mesh: connected charts, patches and their sweep charts (WL141A).

The imported mesh carrier (coflo.geometry.mesh.MeshChart) takes a patch to be the part of the surface with one dominant
normal class inside one cell of an object-frame grid. Its chart plane is one of three coordinate planes, so a smooth
surface is cut wherever its normal changes class, a cell can hold separate pieces of surface, and the local tangent
(the class axis projected off the normal) turns by a right angle across a class boundary.

Here the chart plane is a parameter plane of the surface itself. One pipeline builds it, in the rest frame of the mesh:

1. Topology. Vertices are welded by position; an edge between two triangles is a *physical boundary* when the winding
   is inconsistent, when the shading normals of the two triangles differ at it (a mesh with vertex normals), or when
   the dihedral angle exceeds ``crease_deg`` (a mesh without them). Mesh borders and non-manifold edges are boundaries.
   A texture seam is not a boundary.
   Zones. A triangle is *curved* when its normal turns more than ``turn_deg`` over one patch size (the turn rate is
   taken from the vertex normals, or from the dihedral angles of a mesh without them), otherwise *flat*; connected
   zones below ``zone_fraction`` patch areas are taken into the zone around them. The line between a flat and a
   curved zone bounds charts like a physical boundary does, so no patch holds a flat face together with part of the
   rounding next to it: a lattice that is regular over the face cannot follow the turn of the local frame that is
   squeezed into the last part of it (WL141A, development probe on the LR3 sofa).
   Lines. The line between zones, and between the normal classes of step 3, does not follow the triangle edges. The
   decision is averaged over the surface (``line_smooth`` patch sizes) into a function that is linear on every triangle,
   and the triangles its level line passes through are split along it (coflo.geometry.lines). The new triangles lie in
   the plane of their parent with interpolated normals and UV, so the surface is that of the given mesh. Edges longer
   than ``line_edge`` patch sizes and smooth pieces of surface below ``line_piece`` patch areas are not split: there the
   lines follow the triangle edges. The split triangles are internal to the chart. A renderer keeps the given mesh, and
   triangle indices that enter or leave the chart (``prim``, ``parent``) are those of the given mesh.
2. Charts from the asset UV. Triangles joined across non-boundary edges with continuous UV, the same UV orientation
   and a non-degenerate UV triangle form an island. An island is normalised by the root of its mean metric (an affine
   map of the UV plane, so the parameter is in rest-frame lengths on average); a triangle whose stretch relative to
   that mean is too anisotropic or too large / small is left out, and the connected parts that remain are charts that
   keep the authored UV (kind ``uv`` when the whole island is kept as one chart, ``uv_part`` otherwise). The mean is
   the log-Euclidean one, so it is the metric of the typical triangle. What is left out for its stretch is tried
   once more as islands of its own and taken whole or not at all: a part of an unwrap at another uniform scale is
   a valid chart by itself, a stretch that grows towards a singular point is not. A chart that overlaps itself in
   the UV plane is left out as a whole. So is a chart smaller than ``island_fraction`` of a
   patch when most of its border is a texture seam on smooth surface (a per-quad or per-patch unwrap): the surface
   continues across such a seam, and a patch bounded by it would be a fragment.
3. Automatic charts for what is left (no UV, or UV left out above). UV seams do not bound them. A smooth sheet whose
   normals stay within ``planar_deg`` is one chart on the plane across its mean normal, with the authored UV direction
   as in-plane axis where the triangles have one (kind ``uv_axis``) and the long axis of the sheet otherwise (kind
   ``geometry``). Any other sheet is cut by the dominant-normal class of its triangles, and the connected parts are
   charts projected along their class axis (kind ``geometry``). The class is that of the normal averaged over the
   sheet around the triangle (a Gaussian of standard deviation ``class_smooth`` patch sizes), so wrinkles much finer
   than a patch do not fray the class line; the tilt limit and the projection use the normals themselves. Classes and
   the grid are those of the *frame of the body*, the connected piece of mesh: the rotation that aligns the normals of
   the body with the axes as well as a rotation can (the maximum of the area-weighted fourth powers of the normal
   components, reached from the object frame by plane rotations), used when it aligns the normals materially better
   than the object frame does (``frame_gain``). A body modelled at an angle to the object axes therefore gets the
   classes of its own faces; a body along the object axes, or without preferred directions, keeps the object frame.
   All class charts of a body share the cells of one grid of the patch size, centred on the extent of the body, so the
   patches on the two sides of a class line lie in the same cell and their lattices meet node on node along the line.
4. Patches. Every chart gets a regular grid in its parameter plane (cells of ``patch_size`` at most); triangles are
   clipped exactly at the cell lines; the connected parts of a cell are patches; a part below the minimum support is
   merged into the neighbouring patch of the same chart with the longest common border. The support of a part is the
   larger of its area over the nominal patch area and the spread of its normals over ``turn_full_deg``, so a cell of a
   narrow rounding strip is a patch of its own (the support of a whole chart or region is its area alone). Charts
   that are smaller than the minimum support as a whole (bolts, trim, fragments) cannot be merged into anything in their own plane: those
   that lie in one object-frame grid cell with one dominant-normal class are laid side by side in one parameter plane
   and form one patch (kind ``packed``). That patch is the only kind that holds separate pieces of surface.

A patch is consumed through the sweep chart of the imported carrier, with (a, b) the chart parameters instead of two
coordinate axes: u = (a - a_min) / (a_max - a_min), v the conditional area fraction along b on the section of constant
a, area element area(patch) * w(u) du dv. The area scale of a piece (rest-frame area per parameter area) replaces the
slope factor of a projected triangle, so the measure is exact for any non-degenerate parameterisation; the quality of
the UV only decides how regular the chart is.

A patch of an automatic chart sweeps along the parameter direction its mean normal tilts least to (the rule of the
imported carrier for its two in-plane axes), so next to another class it meets the class line along an edge of
constant v.

Frames. The tangent is the direction of increasing a on the surface: per-triangle dx/da, averaged at the welded
vertices of a chart, interpolated over the triangle and projected off the normal; in a class chart it is the first
in-plane axis of the chart, whatever direction a patch sweeps along. It is continuous inside a chart of a mesh with
vertex normals, and it is a property of the rest frame, so it turns rigidly with the object.

Nothing here depends on the pose: the atlas is built once from (rest-frame vertices, faces, normals, UV, patch size,
options), and a rigid edit only changes the rigid map from the rest frame to the world.
"""

from dataclasses import dataclass, asdict
import math

import numpy as np
import torch

from .lines import carry, split_triangles, surface_average
from .mesh import MeshChart, _clip, _split, _section, DT, _PAD

KINDS = ("uv", "uv_part", "uv_axis", "geometry", "packed")
REASONS = ("kept", "no_uv", "degenerate", "anisotropy", "scale", "overlap", "unused", "fragment")
_BIG = 1 << 40


@dataclass(frozen=True)
class AtlasOptions:
    """Rules of the atlas. Angles in degrees; fractions are of the nominal patch area ``patch_size ** 2``."""

    use_uv: bool = True                # False: geometry-only construction (the asset UV is ignored)
    crease_deg: float = 30.0           # dihedral angle of a physical crease on a mesh without vertex normals
    normal_split_deg: float = 2.0      # difference of shading normals at an edge that makes it a boundary
    max_anisotropy: float = 3.0        # stretch ratio of a UV triangle relative to the mean metric of its chart
    max_scale: float = 3.0             # area scale of a UV triangle relative to the mean of its chart (and its inverse)
    max_overlap: float = 0.01          # share of a UV chart that may lie over itself in the UV plane
    island_fraction: float = 1.0       # a UV chart below this area whose border is mostly seam on smooth surface is not kept
    planar_deg: float = 5.0            # a region whose normals spread less than this is planar
    body_frame: bool = True            # normal classes and grid in the frame the normals of a body are aligned to
    frame_gain: float = 0.05           # rise of the alignment of the normals (0..2/3) a body frame must bring to be used
    limit_deg: float = 75.0            # no triangle of an automatic chart is tilted more than this off the chart axis
    turn_deg: float = 30.0             # a triangle is curved when the normal turns more than this across one patch size
    zone_fraction: float = 2.0         # a flat or curved zone below this area is taken into the zone around it
    class_smooth: float = 0.1          # normals are averaged over this length (in patch sizes) to choose the normal class; 0: not
    line_smooth: float = 0.05          # flat / curved is averaged over this length (in patch sizes) and triangles are split
    #                                    along the lines of zones and classes; 0: the lines follow triangle edges
    line_edge: float = 1.0             # an edge longer than this (in patch sizes) is not split: the mesh does not resolve the line
    line_piece: float = 1.0            # smooth pieces of surface below this many patch areas are not cut
    line_fit: float = 0.0              # the averages behind the lines are no longer than this many radii of a smooth piece of surface (one over the mean turn of its normal per length); 0: no such limit
    fragment: float = 0.05             # with line_smooth: a part below this area that the tilt limit cut off joins a neighbour it fits
    turn_full_deg: float = 90.0        # a part whose normals spread this much has the support of a whole patch
    min_fraction: float = 0.25         # support below which a cell part or a chart is merged or packed
    max_fraction: float = 2.0          # a merge never grows a patch beyond this
    weld: float = 1e-6                 # welding distance, relative to the bounding-box diagonal


# ------------------------------------------------------------------------------------------------ small tools
def components(n, a, b):
    """Labels (the smallest member index) of the connected components of n nodes under the edges (a[i], b[i])."""
    label = np.arange(n, dtype=np.int64)
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    if not len(a):
        return label
    while True:
        la, lb = label[a], label[b]
        lo, hi = np.minimum(la, lb), np.maximum(la, lb)
        move = lo != hi
        if not move.any():
            return label
        np.minimum.at(label, hi[move], lo[move])
        while True:
            jump = label[label]
            if np.array_equal(jump, label):
                break
            label = jump


def _dense(label, mask=None):
    """Consecutive ids (in order of first appearance of the sorted labels) of the labelled entries; -1 elsewhere."""
    out = np.full(len(label), -1, np.int64)
    rows = np.arange(len(label)) if mask is None else np.nonzero(mask)[0]
    if len(rows):
        _, inverse = np.unique(label[rows], return_inverse=True)
        out[rows] = np.asarray(inverse).reshape(-1)
    return out


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def overlap_fraction(P, budget=20_000_000):
    """Share of the covered area of 2D triangles P [n, 3, 2] that is covered more than once (pixel-centre raster; the
    resolution is lowered until the pixel tests fit the budget)."""
    n = len(P)
    if n < 2:
        return 0.0
    lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
    ext = float((hi - lo).max())
    if not ext > 0:
        return 0.0
    R = int(min(1024, max(64, 4 * math.sqrt(n))))
    while True:
        Q = (P - lo) / ext * (R * 0.9871) + 0.4142      # off the lattice: regular UV grids do not sit on pixel centres
        first = np.ceil(Q.min(1) - 0.5).astype(np.int64)
        last = np.floor(Q.max(1) - 0.5).astype(np.int64)
        width = (last - first + 1).max(1)
        rows_all = np.nonzero(width > 0)[0]
        if not len(rows_all):
            return 0.0
        level = np.ceil(np.log2(width[rows_all])).astype(np.int64)
        cost = float((4.0 ** level).sum())
        if cost <= budget or R <= 16:
            break
        R = max(16, int(R * math.sqrt(budget / cost)))
    count = np.zeros((R + 2) * (R + 2), np.int32)
    for k in np.unique(level):
        s = 1 << int(k)
        rows = rows_all[level == k]
        off = np.stack(np.meshgrid(np.arange(s), np.arange(s), indexing="ij"), -1).reshape(-1, 2)
        step = max(1, 2_000_000 // (s * s))
        for c in range(0, len(rows), step):
            r = rows[c:c + step]
            pix = first[r][:, None, :] + off[None]
            pt = pix + 0.5
            A, B, C = Q[r, 0][:, None], Q[r, 1][:, None], Q[r, 2][:, None]
            e0 = (B[..., 0] - A[..., 0]) * (pt[..., 1] - A[..., 1]) - (B[..., 1] - A[..., 1]) * (pt[..., 0] - A[..., 0])
            e1 = (C[..., 0] - B[..., 0]) * (pt[..., 1] - B[..., 1]) - (C[..., 1] - B[..., 1]) * (pt[..., 0] - B[..., 0])
            e2 = (A[..., 0] - C[..., 0]) * (pt[..., 1] - C[..., 1]) - (A[..., 1] - C[..., 1]) * (pt[..., 0] - C[..., 0])
            inside = ((e0 > 0) & (e1 > 0) & (e2 > 0)) | ((e0 < 0) & (e1 < 0) & (e2 < 0))
            inside &= (pix >= 0).all(-1) & (pix <= R + 1).all(-1)
            idx = (pix[..., 0] * (R + 2) + pix[..., 1])[inside]
            np.add.at(count, idx, 1)
    covered = int(count.sum())
    return float(np.clip(count - 1, 0, None).sum()) / covered if covered else 0.0


# ------------------------------------------------------------------------------------------------ topology
def topology(X, F, N=None, UV=None, options=AtlasOptions(), unit=True):
    """Welded edge structure of a mesh (rest-frame vertices X, faces F, optional vertex normals N and UV).

    Returns a dict with per triangle: ``good`` (has area), ``area``, ``geo`` (unit normal); ``nbr`` [T, 3] (triangle
    across local edge k, or -1), ``physical`` and ``uv_cont`` [T, 3] for those edges; ``W`` (welded vertex of every
    vertex); the list (``e_t1``, ``e_k1``, ``e_t2``, ``e_k2``, ``e_len``, ``e_cos``); and counts.
    """
    X = np.asarray(X, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    T = len(F)
    tri = X[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    good = np.isfinite(area) & (area > 0)
    if not good.any():
        raise ValueError("Mesh has no triangle with area")
    used = tri[good].reshape(-1, 3)
    lo, hi = used.min(0), used.max(0)
    diag = float(np.linalg.norm(hi - lo))
    geo = np.zeros_like(cr)
    geo[good] = cr[good] / (2 * area[good])[:, None]
    q = np.round((X - lo) / max(options.weld * diag, 1e-300)).astype(np.int64)
    _, W = np.unique(q, axis=0, return_inverse=True)
    W = np.asarray(W).reshape(-1)
    WF = W[F]
    good &= (WF[:, 0] != WF[:, 1]) & (WF[:, 1] != WF[:, 2]) & (WF[:, 2] != WF[:, 0])
    rows = np.nonzero(good)[0]
    t = np.repeat(rows, 3)
    k = np.tile(np.arange(3), len(rows))
    v0, v1 = WF[t, k], WF[t, (k + 1) % 3]
    key = np.minimum(v0, v1) * (int(W.max()) + 1) + np.maximum(v0, v1)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.concatenate(([True], ks[1:] != ks[:-1]))
    first = np.nonzero(start)[0]
    cnt = np.diff(np.concatenate((first, [len(ks)])))
    pair = first[cnt == 2]
    h1, h2 = order[pair], order[pair + 1]
    t1, k1, t2, k2 = t[h1], k[h1], t[h2], k[h2]
    consistent = v0[h1] == v1[h2]
    cosd = (geo[t1] * geo[t2]).sum(1)
    a1, b1 = F[t1, k1], F[t1, (k1 + 1) % 3]
    a2, b2 = F[t2, (k2 + 1) % 3], F[t2, k2]                    # a1 <-> a2 and b1 <-> b2 on a consistent edge
    if N is not None:
        given = np.asarray(N, np.float64).reshape(-1, 3)
        N = _unit(given)
        ncos = np.minimum((N[a1] * N[a2]).sum(1), (N[b1] * N[b2]).sum(1))
        physical = ~consistent | (ncos < math.cos(math.radians(options.normal_split_deg)))
    else:
        physical = ~consistent | (cosd < math.cos(math.radians(options.crease_deg)))
    if UV is not None:
        UV = np.asarray(UV, np.float64).reshape(-1, 2)
        tol = 1e-6 * max(float(np.ptp(UV[F[good]].reshape(-1, 2), axis=0).max()), 1e-300)
        uv_cont = consistent & (np.abs(UV[a1] - UV[a2]).max(1) <= tol) & (np.abs(UV[b1] - UV[b2]).max(1) <= tol)
    else:
        uv_cont = np.zeros(len(t1), bool)
    nbr = np.full((T, 3), -1, np.int64)
    phys = np.ones((T, 3), bool)
    cont = np.zeros((T, 3), bool)
    nbr[t1, k1], nbr[t2, k2] = t2, t1
    phys[t1, k1], phys[t2, k2] = physical, physical
    cont[t1, k1], cont[t2, k2] = uv_cont, uv_cont
    # turn of the normal per unit length at every triangle
    rate = np.zeros(T)
    if N is not None:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            turn = np.arccos(np.clip((N[F[:, i]] * N[F[:, j]]).sum(1), -1, 1))
            rate = np.maximum(rate, np.where(good, turn / np.maximum(np.linalg.norm(X[F[:, i]] - X[F[:, j]], axis=1), 1e-300), 0.0))
    else:
        centre = tri.mean(1)
        turn = np.arccos(np.clip(cosd, -1, 1)) / np.maximum(np.linalg.norm(centre[t1] - centre[t2], axis=1), 1e-300)
        turn = np.where(physical, 0.0, turn)                 # a crease is a boundary, not curvature
        np.maximum.at(rate, t1, turn)
        np.maximum.at(rate, t2, turn)
    if N is not None and not unit:                       # normals interpolated on split triangles keep their length, so
        N = given                                        # interpolating them again gives the normal of the given triangle
    return dict(X=X, F=F, N=N, UV=UV, T=T, good=good, area=area, geo=geo, W=W, WF=WF, nbr=nbr, physical=phys, rate=rate,
                uv_cont=cont, diag=diag, lo=lo, hi=hi, e_t1=t1, e_k1=k1, e_t2=t2, e_k2=k2,
                e_len=np.linalg.norm(X[a1] - X[b1], axis=1), e_cos=cosd, e_physical=physical, e_uv_cont=uv_cont,
                border_edges=int((cnt == 1).sum()), nonmanifold_edges=int((cnt > 2).sum()),
                inconsistent_edges=int((~consistent).sum()))


def zones(top, patch_size, options, curved=None):
    """Flat and curved zones (``curved`` [T]: the decision per triangle, when it is made already): sets ``curved`` [T] and ``e_cut`` (edges that bound charts: physical boundaries and the
    lines between a flat and a curved zone) in ``top``."""
    T, good, area = top["T"], top["good"], top["area"]
    t1, t2 = top["e_t1"], top["e_t2"]
    if curved is None:
        curved = good & (top["rate"] * patch_size > math.radians(options.turn_deg))
    floor = options.zone_fraction * patch_size ** 2
    for _ in range(2):
        same = ~top["e_physical"] & (curved[t1] == curved[t2])
        lab = components(T, t1[same], t2[same])
        size = np.bincount(lab, weights=np.where(good, area, 0.0), minlength=T)
        other = ~top["e_physical"] & (curved[t1] != curved[t2])
        touches = np.zeros(T, bool)                          # the zone has a neighbour of the other kind
        touches[lab[t1[other]]] = True
        touches[lab[t2[other]]] = True
        flip = good & (size[lab] < floor) & touches[lab]
        if not flip.any():
            break
        curved = curved ^ flip
    top["curved"] = curved
    top["e_cut"] = top["e_physical"] | (curved[t1] != curved[t2])
    return top


def _spread(label, n, weight, normals):
    """Per label: twice the largest angle (degrees) between the normals of its members and their weighted mean."""
    mean = _unit(np.stack([np.bincount(label, weights=weight * normals[:, k], minlength=n) for k in range(3)], 1))
    low = np.ones(n)
    np.minimum.at(low, label, (normals * mean[label]).sum(1))
    return 2 * np.degrees(np.arccos(np.clip(low, -1, 1)))


def uv_jacobian(top):
    """Per triangle: signed UV area ``det`` / 2, dx/du and dx/dv (3-vectors), the metric (uu, uv, vv) and whether the UV
    triangle is non-degenerate."""
    X, F, UV = top["X"], top["F"], top["UV"]
    e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
    d1, d2 = UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    size = np.maximum(np.maximum((d1 ** 2).sum(1), (d2 ** 2).sum(1)), ((d2 - d1) ** 2).sum(1))
    ok = top["good"] & np.isfinite(det) & (np.abs(det) > 1e-9 * size) & (size > 0)
    safe = np.where(ok, det, 1.0)
    Ju = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / safe[:, None]
    Jv = (-e1 * d2[:, 0:1] + e2 * d1[:, 0:1]) / safe[:, None]
    g = np.stack(((Ju * Ju).sum(1), (Ju * Jv).sum(1), (Jv * Jv).sum(1)), 1)
    return dict(det=det, Ju=Ju, Jv=Jv, g=g, ok=ok)


def _sqrt2(g):
    """Symmetric square roots S of 2x2 positive matrices given as rows (uu, uv, vv), and their inverses (same layout)."""
    a, b, c = g[:, 0], g[:, 1], g[:, 2]
    s = np.sqrt(np.maximum(a * c - b * b, 1e-300))
    t = np.sqrt(np.maximum(a + c + 2 * s, 1e-300))
    S = np.stack(((a + s) / t, b / t, (c + s) / t), 1)
    d = S[:, 0] * S[:, 2] - S[:, 1] ** 2
    return S, np.stack((S[:, 2] / d, -S[:, 1] / d, S[:, 0] / d), 1)


def _relative_stretch(g, Si):
    """Anisotropy and area scale of metrics g relative to the mean metric whose inverse root is Si."""
    a, b, c = g[:, 0], g[:, 1], g[:, 2]
    p, q, r = Si[:, 0], Si[:, 1], Si[:, 2]
    m00 = p * (a * p + b * q) + q * (b * p + c * q)
    m01 = p * (a * q + b * r) + q * (b * q + c * r)
    m11 = q * (a * q + b * r) + r * (b * q + c * r)
    tr, det = m00 + m11, np.maximum(m00 * m11 - m01 * m01, 0)
    root = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + root, np.maximum(tr / 2 - root, 1e-300)
    return np.sqrt(l1 / l2), np.sqrt(det)


def _mean_metric(lab, w, g, n):
    """Per label: the area-weighted log-Euclidean mean of the metrics g (rows uu, uv, vv). It is the metric of the
    typical triangle: a region stretched many times more than the rest of its island does not move it much, as it
    would move the arithmetic mean."""
    m = np.stack((np.stack((g[:, 0], g[:, 1]), 1), np.stack((g[:, 1], g[:, 2]), 1)), 1)
    val, vec = np.linalg.eigh(m)
    logm = np.einsum("tik,tk,tjk->tij", vec, np.log(np.maximum(val, 1e-300)), vec)
    tot = np.maximum(np.bincount(lab, weights=w, minlength=n), 1e-300)
    mean = np.stack([np.bincount(lab, weights=w * logm[:, i, j], minlength=n) / tot for i, j in ((0, 0), (0, 1), (1, 1))], 1)
    val, vec = np.linalg.eigh(np.stack((np.stack((mean[:, 0], mean[:, 1]), 1), np.stack((mean[:, 1], mean[:, 2]), 1)), 1))
    out = np.einsum("tik,tk,tjk->tij", vec, np.exp(val), vec)
    G = np.stack((out[:, 0, 0], out[:, 0, 1], out[:, 1, 1]), 1)
    G[tot <= 1e-300] = (1.0, 0.0, 1.0)
    return G, tot


def _uv_charts(top, options, patch_size=1.0):
    """Charts that keep the authored UV. Returns (chart label or -1 [T], parameter corners [T, 3, 2], reason [T],
    whole-island flag [T], island label [T])."""
    T, F, UV, area = top["T"], top["F"], top["UV"], top["area"]
    reason = np.full(T, 1, np.int64)                       # no_uv
    label = np.full(T, -1, np.int64)
    P = np.zeros((T, 3, 2))
    whole = np.zeros(T, bool)
    island = np.full(T, -1, np.int64)
    if UV is None or not options.use_uv:
        reason[top["good"]] = 1 if UV is None else 6
        return label, P, reason, whole, island
    jac = uv_jacobian(top)
    reason[top["good"]] = 2                                # degenerate until shown otherwise
    reason[jac["ok"]] = 0
    sign = jac["det"] > 0
    t1, t2 = top["e_t1"], top["e_t2"]
    joined = ~top["e_cut"] & top["e_uv_cont"] & (sign[t1] == sign[t2])
    use = joined & jac["ok"][t1] & jac["ok"][t2]
    island = np.where(jac["ok"], components(T, t1[use], t2[use]), -1)
    n_island = np.bincount(island[jac["ok"]], minlength=T)
    X, nbr, uv = top["X"], top["nbr"], UV[F]
    pending = jac["ok"].copy()
    for second in (False, True):
        ok = pending.copy()
        for _ in range(1 if second else 4):
            use = joined & ok[t1] & ok[t2]
            lab = components(T, t1[use], t2[use])
            w = np.where(ok, area, 0.0)
            G, tot = _mean_metric(lab, w, jac["g"], T)
            _, Si = _sqrt2(G)
            aniso, scale = _relative_stretch(jac["g"], Si[lab])
            if second:
                # what the first pass left out for its stretch is tried once more as islands of its own: a part of
                # an unwrap at another uniform scale is a valid chart by itself, and it is taken whole or not at
                # all (half the tolerance, in the logarithm). A stretch that grows towards a singular point (the
                # pole of a latitude-longitude unwrap) is not uniform and stays out.
                la, ls = math.sqrt(options.max_anisotropy), math.sqrt(options.max_scale)
                bad = ok & ((aniso > la) | (scale > ls) | (scale < 1 / ls))
                fail = np.zeros(T, bool)
                fail[lab[bad]] = True
                ok &= ~fail[lab]
                break
            bad_a = ok & (aniso > options.max_anisotropy)
            bad_s = ok & ~bad_a & ((scale > options.max_scale) | (scale < 1 / options.max_scale))
            if not (bad_a.any() or bad_s.any()):
                break
            reason[bad_a], reason[bad_s] = 3, 4
            ok &= ~(bad_a | bad_s)
        use = joined & ok[t1] & ok[t2]
        lab = components(T, t1[use], t2[use])
        w = np.where(ok, area, 0.0)
        G, tot = _mean_metric(lab, w, jac["g"], T)
        S, _ = _sqrt2(G)
        Sl = S[lab]
        Q = np.stack((Sl[:, None, 0] * uv[..., 0] + Sl[:, None, 1] * uv[..., 1],
                      Sl[:, None, 1] * uv[..., 0] + Sl[:, None, 2] * uv[..., 1]), -1)
        rows = np.nonzero(ok)[0]
        order = rows[np.argsort(lab[rows], kind="stable")]
        bounds = np.nonzero(np.concatenate(([True], lab[order][1:] != lab[order][:-1], [True])))[0] if len(order) else []
        gone = np.zeros(T, bool)
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e - s >= 16 and overlap_fraction(Q[order[s:e]]) > options.max_overlap:
                gone[order[s:e]] = True
                reason[order[s:e]] = 5
        # fragments: small charts that continue smoothly across their seams
        seam, rim = np.zeros(T), np.zeros(T)
        for k in range(3):
            j = nbr[:, k]
            jj = np.maximum(j, 0)
            length = np.linalg.norm(X[F[:, k]] - X[F[:, (k + 1) % 3]], axis=1)
            outer = ok & ((j < 0) | ~ok[jj] | (lab[jj] != lab))
            smooth = outer & (j >= 0) & ~top["physical"][:, k]
            inner = outer & (j >= 0)                                  # the border of the mesh is not a rim of the unwrap
            rim += np.bincount(lab[inner], weights=length[inner], minlength=T)
            seam += np.bincount(lab[smooth], weights=length[smooth], minlength=T)
        frag = ok & ~gone & (tot[lab] < options.island_fraction * patch_size ** 2) & (seam[lab] > 0.5 * rim[lab])
        reason[frag] = 7
        keep = ok & ~gone & ~frag
        label[keep], P[keep], reason[keep] = lab[keep], Q[keep], 0
        pending = pending & ~ok                            # left out for its stretch
        if not pending.any():
            break
    ok = label >= 0
    kept = np.bincount(island[ok], minlength=T)
    whole = ok & (kept[np.maximum(island, 0)] == n_island[np.maximum(island, 0)])
    same = np.zeros(T, bool)                               # ... and the island is one chart, not several
    lo = np.full(T, T, np.int64)
    hi = np.full(T, -1, np.int64)
    np.minimum.at(lo, island[ok], label[ok])
    np.maximum.at(hi, island[ok], label[ok])
    same[ok] = lo[island[ok]] == hi[island[ok]]
    return label, P, reason, whole & same, island


# ------------------------------------------------------------------------------------------------ automatic charts
def _body_frames(body, n_body, normals, weight, gain, sweeps=32):
    """Frame of every body [B, 3, 3] (rows: its axes in the rest frame): the rotation that aligns the normals of the
    body with the axes as well as a rotation can, the maximum of the area-weighted mean of the summed fourth powers of
    the normal components. It is reached from the object frame by plane rotations with their exact optimum (the phase
    of the fourth harmonic of the normals in the plane). The body keeps the object frame unless that mean rises by more
    than ``gain``: a body modelled along the object axes, or one whose normals prefer no frame, is not turned by the
    slight tilts of its faces."""
    R = np.tile(np.eye(3), (n_body, 1, 1))
    m = normals.copy()
    tot = np.maximum(np.bincount(body, weights=weight, minlength=n_body), 1e-300)
    before = np.bincount(body, weights=weight * (m ** 4).sum(1), minlength=n_body) / tot
    for _ in range(sweeps):
        moved = 0.0
        for i, j in ((0, 1), (0, 2), (1, 2)):
            x, y = m[:, i], m[:, j]
            c = np.bincount(body, weights=weight * (x ** 4 - 6 * x * x * y * y + y ** 4), minlength=n_body)
            q = np.bincount(body, weights=weight * 4 * x * y * (x * x - y * y), minlength=n_body)
            th = np.where(np.hypot(c, q) > 1e-9 * tot, np.arctan2(q, c) / 4, 0.0)
            th = np.where(np.abs(th) < 1e-12, 0.0, th)
            if not th.any():
                continue
            co, si = np.cos(th), np.sin(th)
            ri, rj = R[:, i].copy(), R[:, j].copy()
            R[:, i] = co[:, None] * ri + si[:, None] * rj
            R[:, j] = -si[:, None] * ri + co[:, None] * rj
            ct, st = co[body], si[body]
            m[:, i], m[:, j] = ct * x + st * y, -st * x + ct * y
            moved = max(moved, float(np.abs(th).max()))
        if moved < 1e-10:
            break
    after = np.bincount(body, weights=weight * (m ** 4).sum(1), minlength=n_body) / tot
    return np.where((after - before > gain)[:, None, None], R, np.eye(3)[None])


def _average_over_surface(top, x, edges, length):
    """x [T, k] averaged over the surface with a Gaussian of standard deviation ``length``: area-weighted diffusion
    between the triangles that share one of ``edges``. The number of steps and the step size follow from the mean
    squared distance of neighbouring centroids, so triangles larger than ``length`` are left nearly unchanged."""
    t1, t2 = top["e_t1"][edges], top["e_t2"][edges]
    if length <= 0 or not len(t1):
        return x
    T, area, c = top["T"], top["area"], top["X"][top["F"]].mean(1)
    d2 = max(float(((c[t1] - c[t2]) ** 2).sum(1).mean()), 1e-300)
    steps = max(1, math.ceil(4 * length ** 2 / d2))
    rate = 2 * length ** 2 / (steps * d2)                  # at most one half: a triangle keeps half of its own value
    total = np.bincount(t1, area[t2], T) + np.bincount(t2, area[t1], T)
    on = total > 0
    x = x.copy()
    for _ in range(steps):
        near = np.stack([np.bincount(t1, area[t2] * x[t2, k], T) + np.bincount(t2, area[t1] * x[t1, k], T)
                         for k in range(x.shape[1])], 1)
        x[on] += rate * (near[on] / total[on, None] - x[on])
    return x


def _normal_class(g):
    """Dominant axis and sign of directions g [T, 3]: 0..5."""
    axis = np.argmax(np.abs(g), 1)
    return 2 * axis + (g[np.arange(len(g)), axis] > 0)


def _sheets(top, left, options):
    """Smooth sheets of the triangles ``left``: (edges inside a sheet, sheet label [T], planar [T] by label)."""
    T, geo = top["T"], top["geo"]
    t1, t2 = top["e_t1"], top["e_t2"]
    free = ~top["e_cut"] & left[t1] & left[t2]
    sheet = components(T, t1[free], t2[free])
    w = np.where(left, top["area"], 0.0)
    mean = _unit(np.stack([np.bincount(sheet, weights=w * geo[:, k], minlength=T) for k in range(3)], 1))
    dev = np.where(left, (geo * mean[sheet]).sum(1), 1.0)
    low = np.ones(T)
    np.minimum.at(low, sheet, dev)
    return free, sheet, low >= math.cos(math.radians(options.planar_deg))


def _bodies(top, options):
    """Bodies, the connected pieces of mesh: (label [T], frame of every body [B, 3, 3])."""
    good, t1, t2 = top["good"], top["e_t1"], top["e_t2"]
    both = good[t1] & good[t2]
    body = _dense(components(top["T"], t1[both], t2[both]))
    n_body = int(body.max()) + 1
    if options.body_frame:
        return body, _body_frames(body, n_body, top["geo"], np.where(good, top["area"], 0.0), options.frame_gain)
    return body, np.tile(np.eye(3), (n_body, 1, 1))


def _nodes(top):
    """Node of every corner [T, 3]: the corners at a vertex, joined across the edges that are not physical boundaries."""
    ok = ~top["e_physical"]
    t1, k1, t2, k2 = (top[k][ok] for k in ("e_t1", "e_k1", "e_t2", "e_k2"))
    corner = lambda t, k: 3 * t + k % 3
    label = components(3 * top["T"], np.concatenate((corner(t1, k1), corner(t1, k1 + 1))),
                       np.concatenate((corner(t2, k2 + 1), corner(t2, k2))))
    return _dense(label).reshape(-1, 3)


def _smooth_lines(top, options, patch_size):
    """The mesh with its triangles split along smooth lines between flat and curved zones and between normal classes.
    ``top``: topology with zones of the given mesh. Returns (topology with zones, bodies and classes; source triangle of
    every triangle)."""
    longest = options.line_edge * patch_size
    bodies = _bodies(top, options)
    raw = _normal_class(_average_over_surface(top, np.einsum("tij,tj->ti", bodies[1][bodies[0]], top["geo"]), ~top["e_cut"],
                                              options.class_smooth * patch_size))
    P = top["X"][top["F"]]
    coarse = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1) > longest       # these keep the decision per triangle
    joined = ~top["e_physical"]
    piece = components(top["T"], top["e_t1"][joined], top["e_t2"][joined])      # smooth pieces of surface below the size of a
    whole = np.bincount(piece, np.where(top["good"], top["area"], 0.0), top["T"])[piece] < options.line_piece * patch_size ** 2
    coarse |= whole                                                              # patch are not cut either
    most = np.full(top["T"], np.inf)
    if options.line_fit > 0:                                                     # a thin part: its own radius, not the patch size, says over what length its normals may be averaged
        size, turn = (np.bincount(piece, np.where(top["good"], w, 0.0), top["T"]) for w in (top["area"], top["area"] * top["rate"]))
        most = options.line_fit * (size / np.maximum(turn, 1e-300))[piece]
    source = np.arange(top["T"])
    mesh = {k: top[k] for k in ("X", "N", "UV", "F")}

    def again(mesh, curved):
        out = topology(mesh["X"], mesh["F"], mesh["N"], mesh["UV"], options, unit=False)
        return zones(out, patch_size, options, curved & out["good"])

    curved = top["curved"]
    if curved.any() and not curved[top["good"]].all():
        node = _nodes(top)
        u = surface_average(P, np.where(top["good"], top["area"], 0.0), node, curved[:, None].astype(np.float64),
                            np.minimum(options.line_smooth * patch_size, most)) - 0.5
        mesh, node, source, new = split_triangles(mesh, node, u[:, 0], ~whole, longest=longest)
        if new is not None:
            u = carry(u, new)
            top = again(mesh, np.where(coarse[source], curved[source], u[node, 0].mean(1) > 0))
    # class lines, on the curved sheets that get automatic charts
    left = top["good"] & (_uv_charts(top, options, patch_size)[0] < 0)
    _, sheet, planar = _sheets(top, left, options)
    want = left & ~planar[sheet] & ~whole[source]
    body, curved = bodies[0][source], top["curved"]
    cls = raw[source]
    if want.any():
        node = _nodes(top)
        g = surface_average(top["X"][top["F"]], np.where(top["good"], top["area"], 0.0), node,
                            np.einsum("tij,tj->ti", bodies[1][body], top["geo"]), np.minimum(max(options.class_smooth, options.line_smooth) * patch_size, most[source]))
        split = False
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            for sign in (1.0, -1.0):
                def keep(a, b, t):                         # the two components are the largest at the crossing
                    x = (1 - t)[..., None] * g[a] + t[..., None] * g[b]
                    return np.abs(x[..., i]) >= np.abs(x[..., k])
                mesh, node, parent, new = split_triangles(mesh, node, g[:, i] - sign * g[:, j], want, keep, longest)
                if new is not None:
                    g, split = carry(g, new), True
                    source, want, curved = source[parent], want[parent], curved[parent]
        cls = np.where(coarse[source], raw[source], _normal_class(g[node].mean(1)))
        if split:
            top = again(mesh, curved)
    top["bodies"], top["class"] = (bodies[0][source], bodies[1]), cls
    return top, source


def _join_fragments(top, region, left, free, axes, frame, limit, floor, rounds=4):
    """Regions below the area ``floor`` join the neighbour whose axis they fit best within the tilt limit, if any. The
    limit holds for the mean normal of the neighbour and for its class axis, the axis of ``frame`` [T, 3, 3] (the frame
    of the body, per triangle) a curved chart is projected along."""
    T, geo, area = top["T"], top["geo"], np.where(left, top["area"], 0.0)
    t1, t2 = top["e_t1"][free], top["e_t2"][free]
    for _ in range(rounds):
        size, ax, moved = np.bincount(region, weights=area, minlength=T), axes(region), False
        cross = region[t1] != region[t2]
        r1, r2 = region[t1[cross]], region[t2[cross]]
        for r in np.unique(np.concatenate((r1[size[r1] < floor], r2[size[r2] < floor]))).tolist():
            near = np.unique(np.concatenate((r2[r1 == r], r1[r2 == r])))
            near = near[size[near] > size[r]]
            if not len(near):
                continue
            rows = np.nonzero((region == r) & left)[0]
            if not len(rows):
                continue
            along = ax[near] @ frame[rows[0]].T
            k = np.argmax(np.abs(along), 1)
            own = np.sign(along[np.arange(len(near)), k])[:, None] * frame[rows[0]][k]
            fit = np.minimum((geo[rows] @ ax[near].T).min(0), (geo[rows] @ own.T).min(0))
            best = int(np.argmax(fit))
            if fit[best] > limit:
                region = np.where(region == r, near[best], region)
                size[near[best]] += size[r]
                size[r] = 0.0
                moved = True
        if not moved:
            break
    return region


def _auto_charts(top, left, options, patch_size, Ju=None):
    """Projected charts of the triangles ``left``. Returns (label or -1 [T], parameter corners [T, 3, 2],
    uses-UV-axis flag [T], origin of the body grid along the two parameters or nan [T, 2], the two parameter
    directions [T, 2, 3])."""
    T, area, geo = top["T"], top["area"], top["geo"]
    t1, t2 = top["e_t1"], top["e_t2"]
    w = np.where(left, area, 0.0)
    # a sheet that is not planar is cut by the dominant-normal class of its triangles: the charts of the classes share
    # the cells of one grid, so the patches on the two sides of a class line meet corner to corner. Classes and grid
    # are those of the frame of the body (the connected piece of mesh) the sheet belongs to
    free, sheet, planar = _sheets(top, left, options)
    good = top["good"]
    body, Rb = top["bodies"] if "bodies" in top else _bodies(top, options)
    n_body = len(Rb)
    gb = np.einsum("tij,tj->ti", Rb[body], geo)           # normals in the frame of their body
    if "class" in top:                                     # chosen before the triangles were split along the class lines
        cls = top["class"]
    else:
        cls = _normal_class(_average_over_surface(top, gb, free, options.class_smooth * patch_size))
    cluster = np.where(planar[sheet], sheet, sheet + T * (1 + cls))
    region = components(T, t1[free & (cluster[t1] == cluster[t2])], t2[free & (cluster[t1] == cluster[t2])])
    limit = math.cos(math.radians(options.limit_deg))

    def axes(region):
        return _unit(np.stack([np.bincount(region, weights=w * geo[:, k], minlength=T) for k in range(3)], 1))

    def upright(region):
        """Cosine of the tilt of every triangle off the axis of its region. With split triangles the region is held to the
        class axis it is projected along as well (below: a region that is not planar), whichever is the larger tilt."""
        ax = axes(region)
        out = (geo * ax[region]).sum(1)
        if options.line_smooth > 0:
            low = np.ones(T)
            np.minimum.at(low, region[left], out[left])
            first = np.zeros(T, np.int64)
            first[region[left]] = np.nonzero(left)[0]
            frame = Rb[body[first]]
            along = np.einsum("rij,rj->ri", frame, ax)
            k = np.argmax(np.abs(along), 1)
            own = np.sign(along[np.arange(T), k])[:, None] * frame[np.arange(T), k]
            curved = (low < math.cos(math.radians(options.planar_deg)))[region]
            out = np.where(curved, np.minimum(out, (geo * own[region]).sum(1)), out)
        return out

    # merge regions below the minimum support into the neighbour with the longest common border
    ra = np.bincount(region, weights=w, minlength=T)
    small = np.nonzero((ra > 0) & (ra < options.min_fraction * patch_size ** 2))[0]
    if len(small):
        cross = free & (region[t1] != region[t2])
        ax = axes(region)
        r1, r2, ln = region[t1[cross]], region[t2[cross]], top["e_len"][cross]
        border = {}
        for x, y, l in zip(np.concatenate((r1, r2)).tolist(), np.concatenate((r2, r1)).tolist(), np.concatenate((ln, ln)).tolist()):
            border.setdefault(x, {})
            border[x][y] = border[x].get(y, 0.0) + l
        rows = np.nonzero(left)[0]
        order = rows[np.argsort(region[rows], kind="stable")]
        keys, starts = np.unique(region[order], return_index=True)
        ends = np.concatenate((starts[1:], [len(order)]))
        members = {int(k): order[s:e] for k, s, e in zip(keys, starts, ends)}
        root = {}

        def find(x):
            while x in root:
                x = root[x]
            return x
        for r in small[np.argsort(ra[small], kind="stable")].tolist():
            if r not in border:
                continue
            cand = {}
            for y, l in border[r].items():
                y = find(y)
                if y != r:
                    cand[y] = cand.get(y, 0.0) + l
            best, tris = None, members[r]
            for y, l in sorted(cand.items(), key=lambda item: (-item[1], item[0])):
                target = ax[y]
                if not planar[sheet[members[y][0]]]:        # the projection axis of a class region is its class axis
                    rb = Rb[body[members[y][0]]]
                    along = rb @ ax[y]
                    kk = int(np.argmax(np.abs(along)))
                    target = np.sign(along[kk]) * rb[kk]
                if float((geo[tris] @ target).min()) >= limit:
                    best = y
                    break
            if best is None:
                continue
            root[r] = best
            members[best] = np.concatenate((members[best], tris))
            for y, l in border[r].items():
                border.setdefault(best, {})
                border[best][y] = border[best].get(y, 0.0) + l
        if root:
            region = np.array([find(int(r)) for r in region])
    # no triangle may be tilted beyond the limit off the axis of its region
    for _ in range(3):
        out = left & (upright(region) < limit)
        if not out.any():
            break
        same = free & out[t1] & out[t2] & (region[t1] == region[t2])
        split = components(T, t1[same], t2[same])
        region = _dense(np.where(out, split + T, region))    # consecutive labels: below T for the bincounts
    if options.line_smooth > 0 and options.fragment > 0:
        region = _join_fragments(top, region, left, free, axes, Rb[body], limit, options.fragment * patch_size ** 2)
    out = left & (upright(region) < limit)
    if out.any():                                           # last resort: a chart of its own
        top_label = int(region.max()) + 1
        region = region.copy()
        region[out] = top_label + np.arange(int(out.sum()))
        region = np.where(left, _dense(region, left), -1)
        size = int(region.max()) + 1
        ax = _unit(np.stack([np.bincount(region[left], weights=w[left] * geo[left][:, k], minlength=size) for k in range(3)], 1))
    else:
        region = np.where(left, _dense(region, left), -1)
        size = int(region.max()) + 1 if left.any() else 0
        ax = _unit(np.stack([np.bincount(region[left], weights=w[left] * geo[left][:, k], minlength=size) for k in range(3)], 1)) \
            if size else np.zeros((0, 3))
    # in-plane axis: the authored UV direction where there is one, else the long axis of the region
    X, F = top["X"], top["F"]
    ea = np.zeros((size, 3))
    from_uv = np.zeros(size, bool)
    rows = np.nonzero(left)[0]
    fixed = np.zeros(size, bool)                           # regions on the object grid
    if size:
        low_r = np.ones(size)
        np.minimum.at(low_r, region[rows], (geo[rows] * ax[region[rows]]).sum(1))
        fixed = low_r < math.cos(math.radians(options.planar_deg))
        r_body = np.zeros(size, np.int64)
        r_body[region[rows]] = body[rows]
        rb = Rb[r_body]                                    # [size, 3, 3]
        k = np.argmax(np.abs(np.einsum("rij,rj->ri", rb, ax)), 1)       # the class of the region: its projection axis
        tilt = np.stack([np.bincount(region[rows], weights=area[rows] * np.abs(gb[rows][:, j]), minlength=size) for j in range(3)], 1)
        tilt[np.arange(size), k] = np.inf
        ia = np.argmin(tilt, 1)                            # the sweep runs along the in-plane axis the region tilts least to
        ib = 3 - k - ia
        ax = np.where(fixed[:, None], rb[np.arange(size), k], ax)
    if size:
        if Ju is not None:
            ok = Ju["ok"][rows]
            d = _unit(Ju["Ju"][rows]) * (area[rows] * ok)[:, None]
            acc = np.stack([np.bincount(region[rows], weights=d[:, k], minlength=size) for k in range(3)], 1)
            acc = acc - ax * (acc * ax).sum(1, keepdims=True)
            tot = np.maximum(np.bincount(region[rows], weights=area[rows], minlength=size), 1e-300)
            from_uv = np.linalg.norm(acc, axis=1) > 0.5 * tot
            ea[from_uv] = _unit(acc[from_uv])
        c = X[F[rows]].mean(1)
        wr = area[rows]
        tot = np.maximum(np.bincount(region[rows], weights=wr, minlength=size), 1e-300)
        mu = np.stack([np.bincount(region[rows], weights=wr * c[:, k], minlength=size) for k in range(3)], 1) / tot[:, None]
        # second moment of the surface itself (exact for every triangle: its centroid term and its own spread), so
        # the long axis of a rectangle of two triangles is its long side and a square has none
        cov = np.zeros((size, 3, 3))
        axr = ax[region[rows]]
        terms = [(c - mu[region[rows]], 1.0)] + [(X[F[rows, k]] - c, 1.0 / 12.0) for k in range(3)]
        for dc, weight in terms:
            dc = dc - axr * (dc * axr).sum(1, keepdims=True)
            for i in range(3):
                for j in range(3):
                    cov[:, i, j] += np.bincount(region[rows], weights=weight * wr * dc[:, i] * dc[:, j], minlength=size)
        val, vec = np.linalg.eigh(cov)
        long_axis = vec[:, :, 2]
        flat = val[:, 2] < 1.05 * val[:, 1] + 1e-300                    # no long axis: the object axis least along the normal
        least = np.argmin(np.abs(ax), 1)
        alt = np.zeros((size, 3))
        alt[np.arange(size), least] = 1.0
        long_axis = np.where(flat[:, None], alt, long_axis)
        long_axis = long_axis - ax * (long_axis * ax).sum(1, keepdims=True)
        big = np.argmax(np.abs(long_axis), 1)
        long_axis = long_axis * np.sign(long_axis[np.arange(size), big])[:, None]
        ea[~from_uv] = _unit(long_axis[~from_uv])
    eb = np.cross(ax, ea)
    if size and fixed.any():
        from_uv = from_uv & ~fixed
        f = np.nonzero(fixed)[0]
        ea[f], eb[f] = rb[f, ia[f]], rb[f, ib[f]]
    P = np.zeros((T, 3, 2))
    if size:
        x = X[F[rows]]
        P[rows] = np.stack(((x * ea[region[rows]][:, None]).sum(-1), (x * eb[region[rows]][:, None]).sum(-1)), -1)
    uses = np.zeros(T, bool)
    uses[rows] = from_uv[region[rows]] if size else False
    grid_start = np.full((T, 2), np.nan)                   # origin of the grid of the body along the two parameters
    if size and fixed.any():
        # the grid of a body: cells of the patch size in its frame, centred on its extent
        xb = np.einsum("tij,tkj->tki", Rb[body], X[F])     # corners in the frame of their body [T, 3, 3]
        lo_b = np.full((n_body, 3), np.inf)
        hi_b = np.full((n_body, 3), -np.inf)
        use = np.nonzero(good)[0]
        np.minimum.at(lo_b, body[use], xb[use].min(1))
        np.maximum.at(hi_b, body[use], xb[use].max(1))
        empty = ~np.isfinite(lo_b[:, 0])                      # bodies of degenerate triangles only
        lo_b[empty], hi_b[empty] = 0.0, 0.0
        n_b = np.maximum(1, np.ceil((hi_b - lo_b) / patch_size - 1e-9))
        origin_b = (lo_b + hi_b) / 2 - n_b * patch_size / 2
        on = rows[fixed[region[rows]]]
        ro = region[on]
        grid_start[on] = np.stack((origin_b[body[on], ia[ro]], origin_b[body[on], ib[ro]]), 1)
    plane = np.zeros((T, 2, 3))                            # the two parameter directions of the projection, per triangle
    if size:
        plane[rows] = np.stack((ea[region[rows]], eb[region[rows]]), 1)
    return region, P, uses, grid_start, plane


# ------------------------------------------------------------------------------------------------ atlas
def _segment_meets_cell(p, q, cell, eps=1e-9):
    """True where the segment p -> q (grid units, [m, 2]) meets the closed unit cell at integer corner ``cell``."""
    d = q - p
    t0, t1 = np.zeros(len(p)), np.ones(len(p))
    ok = np.ones(len(p), bool)
    for ax in (0, 1):
        lo, hi = cell[:, ax] - eps, cell[:, ax] + 1 + eps
        par = np.abs(d[:, ax]) < 1e-300
        ok &= ~par | ((p[:, ax] >= lo) & (p[:, ax] <= hi))
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (lo - p[:, ax]) / d[:, ax], (hi - p[:, ax]) / d[:, ax]
        ta, tb = np.where(par, 0.0, np.minimum(ta, tb)), np.where(par, 1.0, np.maximum(ta, tb))
        t0, t1 = np.maximum(t0, ta), np.minimum(t1, tb)
    return ok & (t0 <= t1)


def build_atlas(X, F, N=None, UV=None, patch_size=1.0, options=AtlasOptions(), chunk=200_000):
    """Atlas of a mesh in its rest frame. Returns a dict of numpy arrays for AtlasChart and a ``report``."""
    top = zones(topology(X, F, N, UV, options), float(patch_size), options)
    given, source = top, np.arange(top["T"])
    if options.line_smooth > 0:
        top, source = _smooth_lines(top, options, float(patch_size))
        N, UV = top["N"], top["UV"]
    T, good, area, geo, W, WF = top["T"], top["good"], top["area"], top["geo"], top["W"], top["WF"]
    X, F = top["X"], top["F"]
    nominal = float(patch_size) ** 2
    uv_label, P, reason, whole, island = _uv_charts(top, options, float(patch_size))
    left = good & (uv_label < 0)
    jac = uv_jacobian(top) if (top["UV"] is not None and options.use_uv) else None
    auto_label, P_auto, uses, grid_start, plane = _auto_charts(top, left, options, patch_size, jac)
    P = np.where(left[:, None, None], P_auto, P)
    kind = np.full(T, -1, np.int64)
    kind[uv_label >= 0] = np.where(whole[uv_label >= 0], 0, 1)
    kind[left] = np.where(uses[left], 2, 3)
    combined = np.where(uv_label >= 0, uv_label, np.where(left, T + auto_label, -1))
    chart = _dense(combined, combined >= 0)
    C = int(chart.max()) + 1
    in_chart = chart >= 0
    c_area = np.bincount(chart[in_chart], weights=area[in_chart], minlength=C)
    par = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    rho = np.where(in_chart, area / np.maximum(par, 1e-300), 0.0)
    # tangent: dx/da per triangle, averaged at the welded vertices of a chart
    e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    det = np.where(in_chart, d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], 1.0)
    det = np.where(np.abs(det) > 0, det, 1.0)
    da = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    db = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    da_unit = _unit(da)
    rows = np.nonzero(in_chart)[0]
    vkey = (chart[rows][:, None] * (int(W.max()) + 1) + WF[rows]).reshape(-1)
    _, vinv = np.unique(vkey, return_inverse=True)
    vinv = np.asarray(vinv).reshape(-1)
    acc = np.stack([np.bincount(vinv, weights=np.repeat(area[rows], 3) * np.repeat(da_unit[rows][:, k], 3)) for k in range(3)], 1)
    tangent = np.zeros((T, 3, 3))
    tangent[rows] = acc[vinv].reshape(-1, 3, 3)
    weak = np.linalg.norm(tangent, axis=2) < 1e-9 * np.maximum(area, 1e-300)[:, None]
    tangent = np.where(weak[:, :, None], da_unit[:, None, :], _unit(tangent))
    # on the grid of a body the tangent is one axis of the body per chart (projected off the normal where it is used),
    # whatever axis a patch sweeps along: the patches of a chart then have one frame field, and they share their
    # nodes wherever their lattices meet
    og = np.nonzero(np.isfinite(grid_start[:, 0]))[0]
    if len(og):
        tangent[og] = plane[og, 0][:, None, :]
    # parameter-continuous neighbours inside a chart
    nbr = top["nbr"]
    cont = np.full((T, 3), -1, np.int64)
    scale = max(float(np.abs(P[in_chart]).max()) if in_chart.any() else 1.0, 1e-300)
    for k in range(3):
        j = nbr[:, k]
        ok = (j >= 0) & in_chart & ~top["physical"][:, k]
        ok &= (chart[np.maximum(j, 0)] == chart) & (top["curved"][np.maximum(j, 0)] == top["curved"])
        jj = np.maximum(j, 0)
        pa, pb = P[:, k], P[:, (k + 1) % 3]
        hit = np.zeros(T, bool)
        for kk in range(3):                                  # the same edge seen from the neighbour runs backwards
            same = (WF[jj, kk] == WF[:, (k + 1) % 3]) & (WF[jj, (kk + 1) % 3] == WF[:, k])
            near = (np.abs(P[jj, kk] - pb).max(1) <= 1e-9 * scale) & (np.abs(P[jj, (kk + 1) % 3] - pa).max(1) <= 1e-9 * scale)
            hit |= same & near
        cont[:, k] = np.where(ok & hit, j, -1)
    # charts below the minimum support that share a cell and a normal class are packed into one parameter plane
    c_kind = np.zeros(C, np.int64)
    np.maximum.at(c_kind, chart[in_chart], kind[in_chart])
    n_axis = np.maximum(1, np.ceil((top["hi"] - top["lo"]) / patch_size - 1e-9)).astype(np.int64)
    origin3 = (top["lo"] + top["hi"]) / 2 - n_axis * patch_size / 2
    cen = X[F].mean(1)
    c_cen = np.stack([np.bincount(chart[in_chart], weights=area[in_chart] * cen[in_chart][:, k], minlength=C) for k in range(3)], 1) \
        / np.maximum(c_area, 1e-300)[:, None]
    c_nrm = np.stack([np.bincount(chart[in_chart], weights=area[in_chart] * geo[in_chart][:, k], minlength=C) for k in range(3)], 1)
    tiny = np.nonzero(c_area < options.min_fraction * nominal)[0]
    packed_of = np.full(C, -1, np.int64)
    n_pack = 0
    if len(tiny) > 1:
        cell3 = np.clip(np.floor((c_cen[tiny] - origin3) / patch_size), 0, n_axis - 1).astype(np.int64)
        axis = np.argmax(np.abs(c_nrm[tiny]), 1)
        cls = 2 * axis + (c_nrm[tiny][np.arange(len(tiny)), axis] > 0)
        gkey = ((cls * n_axis[0] + cell3[:, 0]) * n_axis[1] + cell3[:, 1]) * n_axis[2] + cell3[:, 2]
        order = np.lexsort((tiny, np.round(c_cen[tiny][:, 2], 9), np.round(c_cen[tiny][:, 1], 9), np.round(c_cen[tiny][:, 0], 9), gkey))
        gk, ar_ = gkey[order], c_area[tiny][order]
        run, start = 0.0, 0
        groups = []
        for i in range(len(order) + 1):
            if i == len(order) or gk[i] != gk[start] or run + ar_[i] > nominal:
                if i - start > 1:
                    groups.append(tiny[order[start:i]])
                start, run = i, 0.0
            if i < len(order):
                run += ar_[i]
        for members in groups:
            packed_of[members] = n_pack
            n_pack += 1
    if n_pack:
        lo2 = np.full((C, 2), np.inf)
        hi2 = np.full((C, 2), -np.inf)
        np.minimum.at(lo2, chart[in_chart], P[in_chart].min(1))
        np.maximum.at(hi2, chart[in_chart], P[in_chart].max(1))
        shift = np.zeros((C, 2))
        members = np.nonzero(packed_of >= 0)[0]
        order = members[np.lexsort((members, packed_of[members]))]
        offset, last = 0.0, -1
        for c in order.tolist():
            if packed_of[c] != last:
                offset, last = 0.0, packed_of[c]
            shift[c] = (offset - lo2[c, 0], -lo2[c, 1])
            offset += max(hi2[c, 0] - lo2[c, 0], 1e-12 * patch_size)
        P = P + np.where(in_chart[:, None], shift[np.maximum(chart, 0)], 0.0)[:, None, :]
        new = np.where(packed_of >= 0, C + packed_of, np.arange(C))
        unpacked = chart.copy()
        chart = np.where(in_chart, new[np.maximum(chart, 0)], -1)
        chart = _dense(chart, in_chart)
        kind = np.where(in_chart & (packed_of[np.maximum(unpacked, 0)] >= 0), 4, kind)
        C = int(chart.max()) + 1
        c_kind = np.zeros(C, np.int64)
        np.maximum.at(c_kind, chart[in_chart], kind[in_chart])
    packed = c_kind == 4
    # grid of every chart
    lo2 = np.full((C, 2), np.inf)
    hi2 = np.full((C, 2), -np.inf)
    np.minimum.at(lo2, chart[in_chart], P[in_chart].min(1))
    np.maximum.at(hi2, chart[in_chart], P[in_chart].max(1))
    ext = hi2 - lo2
    c_n = np.where(packed[:, None], 1, np.maximum(1, np.ceil(ext / patch_size - 1e-9))).astype(np.int64)
    c_cell = np.where(ext > 0, ext / c_n, patch_size)
    # charts on the grid of their body: cells of the patch size from the origin of that grid
    c_start = np.full((C, 2), np.nan)
    c_start[chart[in_chart]] = grid_start[in_chart]
    on_grid = np.isfinite(c_start[:, 0]) & ~packed
    if on_grid.any():
        g = np.nonzero(on_grid)[0]
        start = c_start[g]                                               # [g, 2]
        first = np.floor((lo2[g] - start) / patch_size + 1e-9)
        last = np.ceil((hi2[g] - start) / patch_size - 1e-9)
        lo2[g] = start + first * patch_size
        c_n[g] = np.maximum(1, last - first).astype(np.int64)
        c_cell[g] = patch_size
    K = int((c_n[:, 0] * c_n[:, 1]).max()) + 1
    polys, pcnt, pown, pcell = [], [], [], []
    for s in range(0, len(rows), chunk):
        own = rows[s:s + chunk]
        ch = chart[own]
        Q = np.zeros((len(own), _PAD, 3))
        Q[:, :3, :2] = np.clip((P[own] - lo2[ch][:, None]) / c_cell[ch][:, None], 0, c_n[ch][:, None])
        cnt = np.full(len(own), 3, np.int64)
        cell = np.zeros((len(own), 3), np.int64)
        for ax in (0, 1):
            Q, cnt, own, cell = _split(Q, cnt, own, cell, ax, _BIG)
        cell[:, :2] = np.minimum(cell[:, :2], c_n[chart[own]] - 1)
        polys.append(Q), pcnt.append(cnt), pown.append(own), pcell.append(cell[:, :2])
    Q, cnt, own, cell = np.concatenate(polys), np.concatenate(pcnt), np.concatenate(pown), np.concatenate(pcell)
    fch = chart[own]
    local = cell[:, 0] * c_n[fch, 1] + cell[:, 1]
    fkey = own * K + local
    order = np.argsort(fkey, kind="stable")
    Q, cnt, own, cell, fch, local, fkey = Q[order], cnt[order], own[order], cell[order], fch[order], local[order], fkey[order]
    nf = len(fkey)
    ar = np.arange(_PAD)
    live = ar[None] < cnt[:, None]
    nxt = np.take_along_axis(Q, ((ar[None] + 1) % np.maximum(cnt, 1)[:, None])[:, :, None], 1)
    shoe = np.where(live, Q[:, :, 0] * nxt[:, :, 1] - nxt[:, :, 0] * Q[:, :, 1], 0.0).sum(1)
    f_area = 0.5 * np.abs(shoe) * c_cell[fch, 0] * c_cell[fch, 1] * rho[own]

    def lookup(tri, loc):
        key = tri * K + loc
        pos = np.minimum(np.searchsorted(fkey, key), nf - 1)
        return pos, fkey[pos] == key
    # connected parts of a cell
    ea_, eb_ = [], []
    for k in range(3):
        j = cont[own, k]
        pos, found = lookup(np.maximum(j, 0), local)
        ok = (j >= 0) & found
        if ok.any():
            r = np.nonzero(ok)[0]
            p = (P[own[r], k] - lo2[fch[r]]) / c_cell[fch[r]]
            q = (P[own[r], (k + 1) % 3] - lo2[fch[r]]) / c_cell[fch[r]]
            meet = _segment_meets_cell(p, q, cell[r].astype(np.float64))
            ea_.append(r[meet]), eb_.append(pos[r][meet])
    part = components(nf, np.concatenate(ea_) if ea_ else [], np.concatenate(eb_) if eb_ else [])
    if packed.any():                                         # a packed chart is one patch
        firstf = np.full(C, nf, np.int64)
        np.minimum.at(firstf, fch, np.arange(nf))
        part = np.where(packed[fch], firstf[fch], part)
    # borders between parts, from the polygon edges that lie on cell lines
    b_a, b_b, b_len = [], [], []
    for k in range(_PAD):
        r = np.nonzero(cnt > k)[0]
        if not len(r):
            break
        p, q = Q[r, k, :2], nxt[r, k, :2]
        for ax in (0, 1):
            line = np.round(p[:, ax])
            on = (np.abs(p[:, ax] - line) < 1e-9) & (np.abs(q[:, ax] - line) < 1e-9)
            step = np.where(line == cell[r, ax], -1, 1)
            to = cell[r].copy()
            to[:, ax] += step
            on &= (to[:, ax] >= 0) & (to[:, ax] < c_n[fch[r], ax])
            length = np.abs(p[:, 1 - ax] - q[:, 1 - ax]) * c_cell[fch[r], 1 - ax]
            on &= length > 0
            rr = r[on]
            loc2 = to[on, 0] * c_n[fch[rr], 1] + to[on, 1]
            for tri in [own[rr]] + [cont[own[rr], kk] for kk in range(3)]:
                pos, found = lookup(np.maximum(tri, 0), loc2)
                ok = (tri >= 0) & found
                b_a.append(rr[ok]), b_b.append(pos[ok]), b_len.append(length[on][ok])
    b_a, b_b, b_len = (np.concatenate(x) if x else np.zeros(0) for x in (b_a, b_b, b_len))
    b_a, b_b = b_a.astype(np.int64), b_b.astype(np.int64)
    p_area = np.bincount(part, weights=f_area, minlength=nf)
    merged_parts = 0
    if len(b_a):
        pa_, pb_ = part[b_a], part[b_b]
        cross = pa_ != pb_
        border = {}
        for x, y, l in zip(pa_[cross].tolist(), pb_[cross].tolist(), b_len[cross].tolist()):
            border.setdefault(x, {})
            border[x][y] = border[x].get(y, 0.0) + l
            border.setdefault(y, {})
            border[y][x] = border[y].get(x, 0.0) + l
        roots = np.unique(part)
        p_support = np.maximum(p_area / nominal, _spread(part, nf, f_area, geo[own]) / options.turn_full_deg)
        small = roots[(p_support[roots] < options.min_fraction) & ~packed[fch[roots]]]
        size = {int(r): float(p_area[r]) for r in roots}
        root = {}

        def find(x):
            while x in root:
                x = root[x]
            return x
        for r in small[np.argsort(p_area[small], kind="stable")].tolist():
            if r not in border or max(size[r] / nominal, p_support[r]) >= options.min_fraction:
                continue
            cand = {}
            for y, l in border[r].items():
                y = find(y)
                if y != r:
                    cand[y] = cand.get(y, 0.0) + l
            best = None
            for y, l in sorted(cand.items(), key=lambda item: (-item[1], item[0])):
                if size[y] + size[r] <= options.max_fraction * nominal:
                    best = y
                    break
            if best is None:
                continue
            root[r] = best
            size[best] += size[r]
            merged_parts += 1
            for y, l in border[r].items():
                border.setdefault(best, {})
                border[best][y] = border[best].get(y, 0.0) + l
        if root:
            part = np.array([find(int(r)) for r in part])
    # order of the patches: by chart, then by the first cell
    gcell = np.concatenate(([0], np.cumsum(c_n[:, 0] * c_n[:, 1])))[fch] + local
    first_cell = np.full(nf, np.iinfo(np.int64).max)
    np.minimum.at(first_cell, part, gcell)
    proots = np.unique(part)
    rank = np.argsort(first_cell[proots] * (nf + 1) + proots, kind="stable")
    index = np.full(nf, -1, np.int64)
    index[proots[rank]] = np.arange(len(proots))
    f_patch = index[part]
    G = len(proots)
    # pieces: the polygons as triangle fans, in the metric parameter plane, with their rest-frame lift
    pieces, pf = [], []
    for k in range(1, _PAD - 1):
        r = np.nonzero(cnt > k + 1)[0]
        if not len(r):
            break
        pieces.append(np.stack((Q[r, 0, :2], Q[r, k, :2], Q[r, k + 1, :2]), 1) * c_cell[fch[r]][:, None] + lo2[fch[r]][:, None])
        pf.append(r)
    pieces, pf = np.concatenate(pieces), np.concatenate(pf)
    parent = own[pf]
    q0 = P[parent]
    dq1, dq2 = q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0]
    dt = dq1[:, 0] * dq2[:, 1] - dq1[:, 1] * dq2[:, 0]
    dp = pieces - q0[:, 0:1]
    w1 = (dp[..., 0] * dq2[:, None, 1] - dp[..., 1] * dq2[:, None, 0]) / dt[:, None]
    w2 = (dp[..., 1] * dq1[:, None, 0] - dp[..., 0] * dq1[:, None, 1]) / dt[:, None]
    wgt = np.stack((1 - w1 - w2, w1, w2), 2)                  # [m, piece vertex, parent vertex]
    lift = np.einsum("mkv,mvx->mkx", wgt, X[F[parent]])
    if N is not None:
        normals = np.einsum("mkv,mvx->mkx", wgt, top["N"][F[parent]])
    else:
        normals = np.repeat(geo[parent][:, None], 3, 1)
    tangents = np.einsum("mkv,mvx->mkx", wgt, tangent[parent])
    # a patch of a projected chart sweeps along the parameter direction towards which it tilts least (the rule of the
    # grid carrier, WL141, for its two in-plane axes): next to another chart of the curved surface the patch then meets
    # it along an edge of constant v, with u running along the line between the charts, not in a point of the chart
    piece_da = da[parent]
    swap = np.zeros(len(pieces), bool)
    pg = (kind[parent] >= 2) & (kind[parent] <= 3)
    if pg.any():
        w0 = 0.5 * np.abs((pieces[:, 1, 0] - pieces[:, 0, 0]) * (pieces[:, 2, 1] - pieces[:, 0, 1])
                          - (pieces[:, 2, 0] - pieces[:, 0, 0]) * (pieces[:, 1, 1] - pieces[:, 0, 1])) * rho[parent]
        fp = f_patch[pf]
        mean = np.stack([np.bincount(fp, weights=w0 * geo[parent][:, k], minlength=G) for k in range(3)], 1)[fp]
        ta = np.abs((mean * plane[parent, 0]).sum(1))
        tb = np.abs((mean * plane[parent, 1]).sum(1))
        swap = pg & (ta - tb > 1e-6 * np.linalg.norm(mean, axis=1))
        pieces = np.where(swap[:, None, None], pieces[:, :, ::-1], pieces)
        piece_da = np.where(swap[:, None], db[parent], piece_da)
    order = np.argsort(pieces[:, :, 0], axis=1, kind="stable")
    take = lambda x: np.take_along_axis(x, order[:, :, None], 1)
    pieces, lift, normals, tangents = take(pieces), take(lift), take(normals), take(tangents)
    projected = 0.5 * np.abs((pieces[:, 1, 0] - pieces[:, 0, 0]) * (pieces[:, 2, 1] - pieces[:, 0, 1])
                             - (pieces[:, 2, 0] - pieces[:, 0, 0]) * (pieces[:, 1, 1] - pieces[:, 0, 1]))
    prho = rho[parent]
    keep = projected * prho > 1e-12 * nominal
    dropped = float((projected * prho)[~keep].sum())
    patch = f_patch[pf]
    sel = np.nonzero(keep)[0]
    sel = sel[np.argsort(patch[sel], kind="stable")]
    pieces, lift, normals, tangents, parent, prho, projected, patch, piece_da, swap = (
        x[sel] for x in (pieces, lift, normals, tangents, parent, prho, projected, patch, piece_da, swap))
    if len(np.unique(patch)) != G:                            # a patch whose pieces were all dropped
        used, patch = np.unique(patch, return_inverse=True)
        patch = np.asarray(patch).reshape(-1)
        remap = np.full(G, -1, np.int64)
        remap[used] = np.arange(len(used))
        f_patch = remap[f_patch]
        G = len(used)
    count = np.bincount(patch, minlength=G)
    offset = np.concatenate(([0], np.cumsum(count)[:-1]))
    w3 = projected * prho
    p_area = np.bincount(patch, weights=w3, minlength=G)
    centre = lift.mean(1)
    p_centre = np.stack([np.bincount(patch, weights=w3 * centre[:, k], minlength=G) for k in range(3)], 1) / p_area[:, None]
    p_chart = chart[parent[offset]]
    p_swap = swap[offset]
    okf = f_patch >= 0
    report = dict(
        triangles=int(given["T"]), triangles_with_area=int(given["good"].sum()), triangles_split=int(T), mesh_area=float(area[good].sum()),
        border_edges=given["border_edges"], nonmanifold_edges=given["nonmanifold_edges"],
        inconsistent_edges=given["inconsistent_edges"], has_uv=top["UV"] is not None, has_normals=N is not None,
        charts=int(C), patches=int(G), merged_parts=int(merged_parts), packed_charts=int(n_pack),
        packed_members=int((packed_of >= 0).sum()),
        area_by_kind={KINDS[k]: float(area[kind == k].sum()) for k in range(len(KINDS))},
        charts_by_kind={KINDS[k]: int((c_kind == k).sum()) for k in range(len(KINDS))},
        area_by_reason={REASONS[k]: float(area[good & (reason == k)].sum()) for k in range(len(REASONS))},
        curved_area=float(area[top["curved"]].sum()),
        dropped_area=dropped)
    return dict(G=G, C=C, patch=patch, parent=parent, pieces=pieces, rho=prho, lift=lift, normals=normals, tangents=tangents,
                count=count, offset=offset, p_area=p_area, p_centre=p_centre, p_chart=p_chart, p_kind=c_kind[p_chart],
                tri_chart=chart, tri_P=P, tri_kind=kind, tri_reason=reason, tri_da=da, c_lo=lo2, c_cell=c_cell, c_n=c_n,
                c_kind=c_kind, c_on_grid=on_grid, p_swap=p_swap, piece_da=piece_da, K=K, f_key=fkey[okf], f_patch=f_patch[okf], geo=geo, area=area, good=good, X=X, F=F,
                smooth=N is not None, mesh_area=float(area[good].sum()), dropped_area=dropped, report=report, top=top, source=source)


# ------------------------------------------------------------------------------------------------ runtime chart
class AtlasChart(MeshChart):
    """Patches and sweep charts of one mesh surface over its atlas (rest frame). Same interface as MeshChart."""

    sections = True                     # the tables of _sections for _coords and _place (False: the sweeps alone)

    def __init__(self, mesh, reference, patch_size, two_sided=False, device=None, elements=None, options=None):
        self.chart, self.sweep = "linear", "atlas"
        self.options = options or AtlasOptions()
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
        N = None
        if mesh.normals is not None:
            N = np.asarray(mesh.normals, np.float64).reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
        UV = None if getattr(mesh, "uv", None) is None else np.asarray(mesh.uv, np.float64).reshape(-1, 2)
        at = build_atlas(X, F, N, UV, self.patch_size, self.options)
        self.report = at["report"]
        self.smooth = at["smooth"]
        self.G = int(at["G"])
        self.NP = self.G * (2 if self.two_sided else 1)
        self.charts = int(at["C"])
        self.triangles = int(len(F))
        self.pieces = int(len(at["patch"]))
        self.mesh_area, self.dropped_area = at["mesh_area"], at["dropped_area"]
        t = lambda x, dtype=DT: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
        pc = at["pieces"]
        self.t_ab = t(np.stack((pc[:, 0, 0], pc[:, 0, 1], pc[:, 1, 0], pc[:, 1, 1], pc[:, 2, 0], pc[:, 2, 1]), 1))
        self.t_rho = t(at["rho"])
        self.t_lift, self.t_normal, self.t_tangent = t(at["lift"]), t(at["normals"]), t(at["tangents"])
        # a triangle index is one of the given mesh outside this class (t_parent, parent(), prim: what a ray hit reports);
        # the arrays tri_* and t_tri are over the split triangles
        self.t_tri, self.t_patch = t(at["parent"], torch.long), t(at["patch"], torch.long)
        self.tri_source = t(at["source"], torch.long)    # ascending
        self.t_parent = self.tri_source[self.t_tri]
        self.t_geo, self.t_da = t(at["geo"][at["parent"]]), t(at["piece_da"])
        self.p_swap = t(at["p_swap"], torch.bool)
        self.p_off, self.p_cnt = t(at["offset"], torch.long), t(at["count"], torch.long)
        self.patch_area, self.p_centre = t(at["p_area"]), t(at["p_centre"])
        self.p_chart, self.p_kind = t(at["p_chart"], torch.long), t(at["p_kind"], torch.long)
        amin = np.minimum.reduceat(pc[:, 0, 0], at["offset"])
        amax = np.maximum.reduceat(pc[:, 2, 0], at["offset"])
        self.p_amin, self.p_amax = t(amin), t(amax)
        self.tri_chart = t(at["tri_chart"], torch.long)
        self.tri_ab, self.tri_x = t(at["tri_P"]), t(at["X"][at["F"]])
        self.tri_kind, self.tri_reason = t(at["tri_kind"], torch.long), t(at["tri_reason"], torch.long)
        self.c_lo, self.c_cell, self.c_n = t(at["c_lo"]), t(at["c_cell"]), t(at["c_n"], torch.long)
        self.c_kind = t(at["c_kind"], torch.long)
        self.tri_curved = t(at["top"]["curved"], torch.bool)
        self.p_curved = self.tri_curved[self.t_tri[self.p_off]]
        self.s_cnt = torch.bincount(self.tri_source, minlength=self.triangles)
        self.s_off = torch.cumsum(self.s_cnt, 0) - self.s_cnt
        self._K = int(at["K"])
        self.f_key, self.f_patch = t(at["f_key"], torch.long), t(at["f_patch"], torch.long)
        self._hash(at["lift"])
        self.fallbacks = 0
        self._strips()
        self._sections()
        self.p_table = self._table()

    # ------------------------------------------------------------------ nearest piece of a point
    def _hash(self, lift, margin=1e-3):
        """Pieces by cell of a rest-frame grid of edge ``patch_size``: the candidates of a point without a triangle."""
        h = self.patch_size
        lo, hi = lift.min(1) - margin * h, lift.max(1) + margin * h
        origin = lo.min(0)
        c0 = np.floor((lo - origin) / h).astype(np.int64)
        c1 = np.floor((hi - origin) / h).astype(np.int64)
        n = c1.max(0) + 1
        span = c1 - c0 + 1
        total = span.prod(1)
        rep = np.repeat(np.arange(len(lift)), total)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(total) - total, total)
        s = span[rep]
        cz = k % s[:, 2]
        cy = (k // s[:, 2]) % s[:, 1]
        cx = k // (s[:, 2] * s[:, 1])
        code = ((c0[rep, 0] + cx) * n[1] + c0[rep, 1] + cy) * n[2] + c0[rep, 2] + cz
        order = np.argsort(code, kind="stable")
        keys, start, count = np.unique(code[order], return_index=True, return_counts=True)
        t = lambda x, dtype=torch.long: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=self.device)
        self.h_key, self.h_off, self.h_cnt, self.h_piece = t(keys), t(start), t(count), t(rep[order])
        self._h_origin, self._h_n = t(origin, DT), t(n)

    def _lists(self, off, cnt, total):
        """Yield (rows, index [m, K], live [m, K]) over lists (off, cnt) with a bounded number of elements per batch."""
        level = torch.ceil(torch.log2(cnt.clamp_min(1).to(DT))).long()
        for k in torch.unique(level).tolist():
            rows = torch.nonzero((level == k) & (cnt > 0))[:, 0]
            if not len(rows):
                continue
            K = int(cnt[rows].max())
            ar = torch.arange(K, device=off.device)
            step = max(1, self.elements // (4 * K))
            for s in range(0, len(rows), step):
                r = rows[s:s + step]
                yield r, (off[r][:, None] + ar[None]).clamp_max(total - 1), ar[None] < cnt[r][:, None]

    def _distance(self, x, idx):
        """Distance of points x [m, 3] from pieces idx [m, K] and the parameters (a, b) of the nearest point of each."""
        X0 = self.t_lift[idx, 0]
        e1, e2 = self.t_lift[idx, 1] - X0, self.t_lift[idx, 2] - X0
        d = x[:, None, :] - X0
        d11, d12, d22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
        b1, b2 = (d * e1).sum(-1), (d * e2).sum(-1)
        den = (d11 * d22 - d12 * d12).clamp_min(1e-300)
        w1 = ((d22 * b1 - d12 * b2) / den).clamp(0, 1)
        w2 = ((d11 * b2 - d12 * b1) / den).clamp(0, 1)
        over = (w1 + w2).clamp_min(1)
        w1, w2 = w1 / over, w2 / over
        dist = torch.linalg.norm(d - w1[..., None] * e1 - w2[..., None] * e2, dim=-1)
        ab = self.t_ab[idx]
        a = ab[..., 0] + w1 * (ab[..., 2] - ab[..., 0]) + w2 * (ab[..., 4] - ab[..., 0])
        b = ab[..., 1] + w1 * (ab[..., 3] - ab[..., 1]) + w2 * (ab[..., 5] - ab[..., 1])
        return dist, a, b

    def _nearest(self, x, off, cnt, pieces=None):
        """Nearest piece among per-point lists: (distance, piece, a, b). ``pieces`` maps list entries to pieces."""
        m = len(x)
        best = torch.full((m,), math.inf, dtype=DT, device=x.device)
        piece = torch.zeros(m, dtype=torch.long, device=x.device)
        a, b = torch.zeros(m, dtype=DT, device=x.device), torch.zeros(m, dtype=DT, device=x.device)
        total = self.pieces if pieces is None else len(pieces)
        for r, idx, live in self._lists(off, cnt, total):
            if pieces is not None:
                idx = pieces[idx]
            dist, aa, bb = self._distance(x[r], idx)
            dist = torch.where(live, dist, torch.full_like(dist, math.inf))
            value, j = dist.min(1)
            jj = j[:, None]
            best[r], piece[r] = value, idx.gather(1, jj)[:, 0]
            a[r], b[r] = aa.gather(1, jj)[:, 0], bb.gather(1, jj)[:, 0]
        return best, piece, a, b

    def _nearest_any(self, x):
        cell = torch.floor((x - self._h_origin) / self.patch_size).long()
        inside = ((cell >= 0) & (cell < self._h_n)).all(-1)
        code = (cell[:, 0] * self._h_n[1] + cell[:, 1]) * self._h_n[2] + cell[:, 2]
        pos = torch.searchsorted(self.h_key, code).clamp_max(len(self.h_key) - 1)
        found = inside & (self.h_key[pos] == code)
        cnt = torch.where(found, self.h_cnt[pos], torch.zeros_like(pos))
        best, piece, a, b = self._nearest(x, self.h_off[pos], cnt, self.h_piece)
        rows = torch.nonzero(~torch.isfinite(best))[:, 0]
        if len(rows):                                    # no piece in the cell of the point: nearest patch centre
            self.fallbacks += len(rows)
            near = torch.cat([torch.cdist(x[rows[s:s + 4096]], self.p_centre).argmin(1) for s in range(0, len(rows), 4096)])
            best[rows], piece[rows], a[rows], b[rows] = self._nearest(x[rows], self.p_off[near], self.p_cnt[near])
        return best, piece, a, b

    # ------------------------------------------------------------------ sections between the vertices of a patch
    SECTION_ENTRIES = 1 << 23           # no tables above this many entries (40 bytes each): the sweeps do the work

    def _sections(self):
        """Tables of the sweep of every patch between its vertices.

        Between two neighbouring values of the sweep parameter a at which a patch has a vertex, a line of constant a
        meets the same pieces in the same order along b, and the length of every section is linear in a. So is the
        weighted length before a piece, and the whole weighted length of the line. The tables keep, for every such
        interval and every piece that crosses it, the weighted length before the piece at the two ends of the
        interval (the entries of an interval in their order along b), and the whole length at the two ends. A point
        whose piece is known then needs one entry in place of a sweep over the pieces its line meets (``_coords``),
        and the inverse map a search in the entries of one interval (``_place``).

        Left to the sweeps: intervals in which the order along b changes (pieces that overlap in the chart), pieces
        without area, and whatever does not find its entry. No tables above SECTION_ENTRIES entries, or when the
        pieces are not stored patch by patch (then there are no strips either)."""
        self.x_key = None
        dev, P = self.t_ab.device, self.pieces
        if not self.sections or self.b_piece is None or not P:
            return
        zeros = lambda n, dtype=DT: torch.zeros(n, dtype=dtype, device=dev)
        g = torch.repeat_interleave(torch.arange(len(self.p_cnt), device=dev), self.p_cnt)
        # the distinct vertex parameters of every patch, patch by patch, and where the vertices of a piece are among them
        va, vg = self.t_ab[:, (0, 2, 4)].reshape(-1), g[:, None].expand(-1, 3).reshape(-1)
        order = torch.sort(va, stable=True).indices
        order = order[torch.sort(vg[order], stable=True).indices]
        sa, sg = va[order], vg[order]
        new = torch.ones(len(sa), dtype=torch.bool, device=dev)
        new[1:] = (sa[1:] != sa[:-1]) | (sg[1:] != sg[:-1])
        at = torch.empty(3 * P, dtype=torch.long, device=dev)
        at[order] = torch.cumsum(new, 0) - 1
        at = at.view(P, 3)
        bp_a, bp_g = sa[new], sg[new]
        E = len(bp_a)                   # interval e lies between the values e and e + 1 (of one patch)
        span = at[:, 2] - at[:, 0]      # a piece crosses the intervals from its first vertex to its last
        M = int(span.sum())
        if M == 0 or M > self.SECTION_ENTRIES:
            return
        rep = torch.repeat_interleave(torch.arange(P, device=dev), span)
        e = at[rep, 0] + torch.arange(M, device=dev) - torch.repeat_interleave(torch.cumsum(span, 0) - span, span)
        a0 = bp_a[e]
        w = bp_a[e + 1] - a0
        ab, rho = self.t_ab[rep], self.t_rho[rep]
        # two lines inside the interval give the linear functions; their values at its ends follow
        lo_q, hi_q, _, _ = _section(ab, a0 + .25 * w)
        lo_r, hi_r, _, _ = _section(ab, a0 + .75 * w)
        ends = lambda q, r: (q - .5 * (r - q), r + .5 * (r - q))
        l0, l1 = ends(hi_q - lo_q, hi_r - lo_r)
        lam0, lam1 = rho * l0.clamp_min(0), rho * l1.clamp_min(0)
        m0, m1 = ends(.5 * (lo_q + hi_q), .5 * (lo_r + hi_r))
        keep = (lam0 > 0) | (lam1 > 0)                              # a piece without area carries nothing
        e, rep, lam0, lam1, m0, m1 = (x[keep] for x in (e, rep, lam0, lam1, m0, m1))
        M = len(e)
        if M == 0:
            return
        order = torch.sort(m0 + m1, stable=True).indices            # along b at the middle of the interval
        order = order[torch.sort(e[order], stable=True).indices]
        e, rep, lam0, lam1, m0, m1 = (x[order] for x in (e, rep, lam0, lam1, m0, m1))
        cnt = torch.bincount(e, minlength=E)
        off = torch.cumsum(cnt, 0) - cnt
        B0, B1, T0, T1 = zeros(M), zeros(M), zeros(E), zeros(E)
        ok = cnt > 0
        for r, idx, live in self._lists(off, cnt, M):
            x0, x1 = lam0[idx] * live, lam1[idx] * live
            c0, c1 = torch.cumsum(x0, 1), torch.cumsum(x1, 1)
            B0[idx[live]], B1[idx[live]] = (c0 - x0)[live], (c1 - x1)[live]
            T0[r], T1[r] = c0[:, -1], c1[:, -1]
            if idx.shape[1] > 1:                                    # the same order along b at both ends
                y0, y1 = m0[idx], m1[idx]
                both = live[:, 1:]
                extent = torch.where(live, torch.maximum(y0, y1), torch.full_like(y0, -math.inf)).max(1).values \
                    - torch.where(live, torch.minimum(y0, y1), torch.full_like(y0, math.inf)).min(1).values
                slack = 1e-9 * extent[:, None]
                ok[r] &= (~both | ((y0[:, 1:] - y0[:, :-1] >= -slack) & (y1[:, 1:] - y1[:, :-1] >= -slack))).all(1)
        self.x_a, self.x_ok, self.x_T0, self.x_T1 = bp_a, ok, T0, T1
        self.x_cnt = torch.bincount(bp_g, minlength=len(self.p_cnt))
        self.x_off = torch.cumsum(self.x_cnt, 0) - self.x_cnt
        self.x_steps = max(1, int(self.x_cnt.max())).bit_length() + 1
        self.x_eoff, self.x_ecnt = off, cnt
        self.x_esteps = max(1, int(cnt.max())).bit_length() + 1
        self.x_piece, self.x_B0, self.x_B1 = rep, B0, B1
        key = e * P + rep
        order = torch.sort(key).indices
        self.x_pos = order
        # the pieces of every (split triangle, patch)
        pair = self.t_tri * len(self.p_cnt) + g
        order2 = torch.sort(pair, stable=True).indices
        self.y_key, count = torch.unique_consecutive(pair[order2], return_counts=True)
        self.y_cnt, self.y_off, self.y_piece = count, torch.cumsum(count, 0) - count, order2
        self.x_key = key[order]

    def _interval(self, g, a):
        """Interval of the sweep parameter a in patches g, the share of a inside it, and whether the tables hold
        there: (interval, share, usable)."""
        lo = self.x_off[g]
        hi = lo + self.x_cnt[g] - 2
        some = hi >= lo
        hi = torch.maximum(hi, lo)
        for _ in range(self.x_steps):                               # the last value that is not above a
            mid = (lo + hi + 1) // 2
            up = self.x_a[mid] <= a
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid - 1)
            hi = torch.maximum(hi, lo)
        a0 = self.x_a[lo]
        w = self.x_a[(lo + 1).clamp_max(len(self.x_a) - 1)] - a0
        t = (a - a0) / torch.where(w > 0, w, torch.ones_like(w))
        return lo, t, some & (w > 0) & (t >= -1e-9) & (t <= 1 + 1e-9) & self.x_ok[lo]

    def _coords_table(self, g, a, b, prim, piece):
        """``_coords`` from the tables of ``_sections``: (done, off, piece, u, v); done marks the rows it answers, off
        those whose point lies off every piece it may take (the sweep over all pieces of the patch has to place them)."""
        m, dev = len(g), g.device
        # the piece of the point: among the pieces of its split triangle in the patch, or the given one
        hinted = prim >= 0
        pos = torch.searchsorted(self.y_key, prim.clamp_min(0) * len(self.p_cnt) + g).clamp_max(len(self.y_key) - 1)
        hinted_ok = hinted & (self.y_key[pos] == prim * len(self.p_cnt) + g)
        off = torch.where(hinted_ok, self.y_off[pos], torch.zeros_like(pos))
        cnt = torch.where(hinted_ok, self.y_cnt[pos], torch.ones_like(pos))
        top = a >= self.p_amax[g]
        best = torch.full((m,), math.inf, dtype=DT, device=dev)
        j = torch.zeros(m, dtype=torch.long, device=dev)
        lo_j, hi_j = torch.zeros(m, dtype=DT, device=dev), torch.zeros(m, dtype=DT, device=dev)
        most = int(cnt.max()) if m else 0
        for k in range(min(most, 16)):
            r = slice(None) if k == 0 else torch.nonzero(cnt > k)[:, 0]     # few triangles have more than one piece
            c = self.y_piece[(off[r] + k).clamp_max(len(self.y_piece) - 1)] if k else \
                torch.where(hinted_ok, self.y_piece[off.clamp_max(len(self.y_piece) - 1)], piece)
            ab, ar, br = self.t_ab[c], a[r], b[r]
            lo, hi, length, _ = _section(ab, ar, top[r])
            d = torch.maximum(torch.maximum(ab[:, 0] - ar, ar - ab[:, 4]), torch.maximum(lo - br, br - hi)).clamp_min(0)
            d = d + ((length <= 0) & (lo < hi)) * 1e-30
            if k == 0:
                best, j, lo_j, hi_j = d, c, lo, hi
                continue
            better = d < best[r]
            rows = r[better]
            best[rows], j[rows], lo_j[rows], hi_j[rows] = d[better], c[better], lo[better], hi[better]
        e, t, usable = self._interval(g, a)
        key = e * self.pieces + j
        at = torch.searchsorted(self.x_key, key).clamp_max(len(self.x_key) - 1)
        entry = self.x_pos[at]
        total = self.x_T0[e] + t * (self.x_T1[e] - self.x_T0[e])
        able = (hinted_ok | ~hinted) & (cnt <= 16)
        done = able & (best == 0) & usable & (self.x_key[at] == key) & (total > 0)
        before = self.x_B0[entry] + t * (self.x_B1[entry] - self.x_B0[entry])
        inner = self.t_rho[j] * (b - lo_j).clamp_min(0).minimum(hi_j - lo_j)
        lo_a, hi_a = self.p_amin[g], self.p_amax[g]
        u = ((a - lo_a) / (hi_a - lo_a).clamp_min(1e-300)).clamp(0, 1)
        v = ((before + inner) / torch.where(total > 0, total, torch.ones_like(total))).clamp(0, 1)
        return done, able & (best > 0), j, u, v

    def _place_table(self, g, a, v):
        """``_place`` from the tables of ``_sections``: (done, b, piece) of the points (a, v) in patches g."""
        e, t, usable = self._interval(g, a)
        total = self.x_T0[e] + t * (self.x_T1[e] - self.x_T0[e])
        done = usable & (total > 0) & (self.x_ecnt[e] > 0)
        target = v.clamp(0, 1) * total
        lo = self.x_eoff[e].clamp_max(len(self.x_piece) - 1)
        hi = torch.maximum(lo + self.x_ecnt[e] - 1, lo).clamp_max(len(self.x_piece) - 1)
        value = lambda k: self.x_B0[k] + t * (self.x_B1[k] - self.x_B0[k])
        for _ in range(self.x_esteps):                              # the last entry that does not begin above the target
            mid = (lo + hi + 1) // 2
            up = value(mid) <= target
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid - 1)
            hi = torch.maximum(hi, lo)
        piece = self.x_piece[lo]
        lo_j, hi_j, _, _ = _section(self.t_ab[piece], a)
        b = lo_j + ((target - value(lo)) / self.t_rho[piece]).clamp_min(0).minimum(hi_j - lo_j)
        return done & torch.isfinite(b), b, piece

    # ------------------------------------------------------------------ forward map
    def _coords(self, g, a, b, prim, piece):
        """Chart coordinates (u, v) and piece of the points with parameters (a, b) in patches g. The piece is chosen
        among the pieces of the split triangle ``prim`` where prim >= 0, and is ``piece`` elsewhere."""
        if self.x_key is None or not len(g):
            return self._coords_sweep(g, a, b, prim, piece)
        done, off, out, u, v = self._coords_table(g, a, b, prim, piece)
        for rows, strips in ((torch.nonzero(~done & ~off)[:, 0], True), (torch.nonzero(off)[:, 0], False)):
            if len(rows):
                out[rows], u[rows], v[rows] = self._coords_sweep(g[rows], a[rows], b[rows], prim[rows], piece[rows], strips)
        return out, u, v

    def _coords_sweep(self, g, a, b, prim, piece, strips=True):
        """``_coords`` by the sweep over the pieces. strips=False: over all pieces of the patches at once, for points
        known to lie off the pieces they may take."""
        m = len(g)
        out = torch.zeros(m, dtype=torch.long, device=g.device)
        u, v = torch.zeros(m, dtype=DT, device=g.device), torch.zeros(m, dtype=DT, device=g.device)
        off = []

        def sweep(batches, strip):
            for r, idx, live, ar in batches:
                ab, rho = self.t_ab[idx], self.t_rho[idx]
                aa, bb = a[r][:, None], b[r][:, None]
                lo, hi, length, _ = _section(ab, aa, aa >= self.p_amax[g[r]][:, None])
                lam = rho * length * live
                total = lam.sum(1)
                d = torch.maximum(torch.maximum(ab[..., 0] - aa, aa - ab[..., 4]), torch.maximum(lo - bb, bb - hi)).clamp_min(0)
                d = d + ((length <= 0) & (lo < hi)) * 1e-30  # on a shared edge: the piece that counts in the section
                pr = prim[r][:, None]
                allowed = torch.where(pr >= 0, self.t_tri[idx] == pr, idx == piece[r][:, None])
                d = torch.where(live & allowed, d, torch.full_like(d, math.inf))
                j = d.argmin(1)
                jj = j[:, None]
                mid = 0.5 * (lo + hi)
                mid_j = mid.gather(1, jj)
                before = (lam * ((mid < mid_j) | ((mid == mid_j) & (ar[None] < jj)))).sum(1)
                lo_j, hi_j = lo.gather(1, jj)[:, 0], hi.gather(1, jj)[:, 0]
                inner = rho.gather(1, jj)[:, 0] * (bb[:, 0] - lo_j).clamp_min(0).minimum(hi_j - lo_j)
                out[r] = idx.gather(1, jj)[:, 0]
                lo_a, hi_a = self.p_amin[g[r]], self.p_amax[g[r]]
                u[r] = ((aa[:, 0] - lo_a) / (hi_a - lo_a).clamp_min(1e-300)).clamp(0, 1)
                v[r] = torch.where(total > 0, (before + inner) / total.clamp_min(1e-300), torch.full_like(total, 0.5)).clamp(0, 1)
                if strip:
                    off.append(r[d.gather(1, jj)[:, 0] > 0])

        # the pieces that the line of constant a meets carry the whole section, and the point lies on one of them;
        # a point off every such piece (rounding, or a patch taken from another part of its triangle) needs the
        # nearest piece among all pieces of the patch
        if not strips:
            sweep(self._batches(g), False)
            return out, u, v
        sweep(self._batches(g, a), self.b_piece is not None)
        rows = torch.cat(off) if off else off
        if len(rows):
            sweep(((rows[r], idx, live, ar) for r, idx, live, ar in self._batches(g[rows])), False)
        return out, u, v

    def _weights(self, piece, a, b):
        ab = self.t_ab[piece]
        det = (ab[:, 2] - ab[:, 0]) * (ab[:, 5] - ab[:, 1]) - (ab[:, 4] - ab[:, 0]) * (ab[:, 3] - ab[:, 1])
        det = torch.where(det.abs() > 0, det, torch.ones_like(det))
        w1 = ((a - ab[:, 0]) * (ab[:, 5] - ab[:, 1]) - (ab[:, 4] - ab[:, 0]) * (b - ab[:, 1])) / det
        w2 = ((ab[:, 2] - ab[:, 0]) * (b - ab[:, 1]) - (a - ab[:, 0]) * (ab[:, 3] - ab[:, 1])) / det
        return torch.stack((1 - w1 - w2, w1, w2), -1)

    def _normal_at(self, piece, w):
        geo = self.t_geo[piece]
        if not self.smooth:
            return geo
        n = (self.t_normal[piece] * w[..., None]).sum(1)
        length = torch.linalg.norm(n, dim=-1, keepdim=True)
        bad = ~torch.isfinite(length[:, 0]) | (length[:, 0] < 1e-12)
        return torch.where(bad[:, None], geo, n / length.clamp_min(1e-30))

    def _frame_at(self, piece, a, b, back):
        """(tangent, normal) of the addressed side at the parameters (a, b) of the given pieces (rest frame)."""
        w = self._weights(piece, a, b)
        n = self._normal_at(piece, w)
        t = (self.t_tangent[piece] * w[..., None]).sum(1)
        t = t - n * (t * n).sum(-1, keepdim=True)
        own = self.t_da[piece]
        own = own - n * (own * n).sum(-1, keepdim=True)
        t = torch.where(torch.linalg.norm(t, dim=-1, keepdim=True) < 1e-6, own, t)
        t = t / torch.linalg.norm(t, dim=-1, keepdim=True).clamp_min(1e-300)
        return t, torch.where(back[:, None], -n, n)

    def _part(self, x, prim):
        """The split triangle that holds the point x of triangle ``prim`` of the given mesh."""
        out = self.s_off[prim].clone()
        rows = torch.nonzero(self.s_cnt[prim] > 1)[:, 0]
        if len(rows):
            best = torch.full((len(rows),), -math.inf, dtype=DT, device=x.device)
            off, cnt, y = self.s_off[prim[rows]], self.s_cnt[prim[rows]], x[rows]
            for k in range(int(cnt.max())):
                tri = off + torch.minimum(cnt - 1, torch.full_like(cnt, k))
                tx = self.tri_x[tri]
                e1, e2, d = tx[:, 1] - tx[:, 0], tx[:, 2] - tx[:, 0], y - tx[:, 0]
                d11, d12, d22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
                b1, b2 = (d * e1).sum(-1), (d * e2).sum(-1)
                den = d11 * d22 - d12 * d12
                w1, w2 = (d22 * b1 - d12 * b2) / den.clamp_min(1e-300), (d11 * b2 - d12 * b1) / den.clamp_min(1e-300)
                inside = torch.minimum(torch.minimum(w1, w2), 1 - w1 - w2)       # positive in the triangle
                inside = torch.where((den > 0) & (self.tri_chart[tri] >= 0), inside, torch.full_like(inside, -math.inf))
                better = inside > best
                best = torch.where(better, inside, best)
                out[rows] = torch.where(better, tri, out[rows])
        return out

    def _triangle_patch(self, x, prim):
        """Patch and parameters of points x on the split triangles prim: (patch, a, b, found)."""
        tx, tp = self.tri_x[prim], self.tri_ab[prim]
        e1, e2, d = tx[:, 1] - tx[:, 0], tx[:, 2] - tx[:, 0], x - tx[:, 0]
        d11, d12, d22 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
        b1, b2 = (d * e1).sum(-1), (d * e2).sum(-1)
        den = (d11 * d22 - d12 * d12).clamp_min(1e-300)
        w1, w2 = (d22 * b1 - d12 * b2) / den, (d11 * b2 - d12 * b1) / den
        ab = tp[:, 0] + w1[:, None] * (tp[:, 1] - tp[:, 0]) + w2[:, None] * (tp[:, 2] - tp[:, 0])
        ch = self.tri_chart[prim]
        c = ch.clamp_min(0)
        cell = torch.floor((ab - self.c_lo[c]) / self.c_cell[c]).long()
        cell = torch.minimum(cell.clamp_min(0), self.c_n[c] - 1)
        key = prim * self._K + cell[:, 0] * self.c_n[c, 1] + cell[:, 1]
        last = len(self.f_key) - 1
        pos = torch.searchsorted(self.f_key, key).clamp_max(last)
        found = (self.f_key[pos] == key) & (ch >= 0)
        first = torch.searchsorted(self.f_key, prim * self._K).clamp_max(last)   # any part of the triangle
        other = ~found & (ch >= 0) & (torch.div(self.f_key[first], self._K, rounding_mode="floor") == prim)
        pos = torch.where(other, first, pos)
        g = self.f_patch[pos]
        swap = self.p_swap[g]                                # the patch sweeps along the other parameter of its chart
        return g, torch.where(swap, ab[:, 1], ab[:, 0]), torch.where(swap, ab[:, 0], ab[:, 1]), found | other

    def locate(self, x, w=None, prim=None, patch=None, tolerance=1e-3):
        """Rest-frame surface points -> (patch, u, v, tangent, normal). See MeshChart.locate."""
        n_pts = len(x)
        device = x.device
        g = torch.zeros(n_pts, dtype=torch.long, device=device)
        a, b = torch.zeros(n_pts, dtype=DT, device=device), torch.zeros(n_pts, dtype=DT, device=device)
        piece = torch.zeros(n_pts, dtype=torch.long, device=device)
        hint = torch.full((n_pts,), -1, dtype=torch.long, device=device)
        if patch is not None:
            g = patch % self.G
            _, piece, a, b = self._nearest(x, self.p_off[g], self.p_cnt[g])
        else:
            todo = torch.ones(n_pts, dtype=torch.bool, device=device)
            if prim is not None:
                pr = self._part(x, prim.clamp(0, self.triangles - 1))
                g, a, b, found = self._triangle_patch(x, pr)
                hint = torch.where(found, pr, hint)
                todo = ~found
            rows = torch.nonzero(todo)[:, 0]
            if len(rows):
                _, piece[rows], a[rows], b[rows] = self._nearest_any(x[rows])
                g[rows] = self.t_patch[piece[rows]]
        piece, u, v = self._coords(g, a, b, hint, piece)
        back = torch.zeros(n_pts, dtype=torch.bool, device=device)
        if self.two_sided:
            if patch is not None:
                back = patch >= self.G
            elif w is not None:
                back = (self._normal_at(piece, self._weights(piece, a, b)) * w).sum(-1) < 0
        t, n = self._frame_at(piece, a, b, back)
        return g + back * self.G, u, v, t, n

    # ------------------------------------------------------------------ inverse map
    def _place(self, patch, u, v):
        """(patch, u, v) -> (rest-frame point, piece, a, b)."""
        device = patch.device
        g = patch % self.G
        a = self._at(g, u)
        if self.x_key is None or not len(g):
            a, b, piece = self._place_sweep(g, a, v)
        else:
            done, b, piece = self._place_table(g, a, v)
            rows = torch.nonzero(~done)[:, 0]
            if len(rows):
                a[rows], b[rows], piece[rows] = self._place_sweep(g[rows], a[rows], v[rows])
        x = (self.t_lift[piece] * self._weights(piece, a, b)[..., None]).sum(1)
        return x, piece, a, b

    def _place_sweep(self, g, a, v):
        """(a, b, piece) of the points (a, v) in patches g by the sweep over the pieces; a moves onto the patch where
        its line meets no piece."""
        device = g.device
        a = a.clone()
        b = torch.zeros_like(a)
        piece = torch.zeros(len(g), dtype=torch.long, device=device)
        none = []

        def sweep(batches, strip):
            for r, idx, live, ar in batches:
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
                br = lo_j + ((t - previous) / rho_j).clamp_min(0).minimum(hi_j - lo_j)
                empty = count == 0                   # the line of constant a meets no piece: nearest piece in a
                if strip:
                    none.append(r[empty])            # taken again below, among all pieces of the patch
                elif bool(empty.any()):
                    gap = torch.maximum(ab[..., 0] - ar_[:, None], ar_[:, None] - ab[..., 4])
                    gap = torch.where(live, gap, torch.full_like(gap, math.inf))
                    je = gap.argmin(1, keepdim=True)
                    j = torch.where(empty[:, None], je, j)
                    ae = torch.minimum(torch.maximum(ar_, ab[..., 0].gather(1, je)[:, 0]), ab[..., 4].gather(1, je)[:, 0])
                    ar_ = torch.where(empty, ae, ar_)
                    lo_e, hi_e, _, _ = _section(ab.gather(1, je[:, :, None].expand(-1, -1, 6))[:, 0], ar_)
                    br = torch.where(empty, 0.5 * (lo_e + hi_e), br)
                a[r], b[r], piece[r] = ar_, br, idx.gather(1, j)[:, 0]

        sweep(self._batches(g, a), self.b_piece is not None)
        rows = torch.cat(none) if none else none
        if len(rows):
            sweep(((rows[r], idx, live, ar) for r, idx, live, ar in self._batches(g[rows])), False)
        return a, b, piece

    def points(self, patch, u, v):
        """(patch, u, v) -> rest-frame (point, tangent, normal)."""
        x, piece, a, b = self._place(patch, u, v)
        t, n = self._frame_at(piece, a, b, patch >= self.G)
        return x, t, n

    def parent(self, patch, u, v):
        """Triangle index of the points (patch, u, v): the prim index a ray hit there reports."""
        return self.t_parent[self._place(patch, u, v)[1]]

    def summary(self):
        area, count = self.patch_area, self.p_cnt
        return dict(triangles=self.triangles, pieces=self.pieces, patches_per_side=self.G, sides=2 if self.two_sided else 1,
                    mesh_area=self.mesh_area, patch_area_sum=float(area.sum()), dropped_area=self.dropped_area,
                    charts=self.charts, smooth=self.smooth, options=asdict(self.options),
                    patch_area_min=float(area.min()), patch_area_median=float(area.median()), patch_area_max=float(area.max()),
                    pieces_per_patch_median=float(count.to(DT).median()), pieces_per_patch_max=int(count.max()),
                    report=self.report)
