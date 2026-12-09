"""Lossless primitive recovery for the inherited clipped native mesh patches."""

from collections import defaultdict

import numpy as np

GRID = 8
REGIONS = {"bmw": ("principal", "other_headlight"), "lr3": ("sofa", "flat_floor"),
           "sharp": ("panel", "distributed")}


def parent_keys(g):
    keys = np.empty(g.N, dtype=np.int64)
    for side in (g.KFRONT, g.KBACK):
        valid = side >= 0
        keys[side[valid]] = g.KEYS[valid]
    xyz = np.asarray(np.unravel_index(keys % np.prod(g.CDIM), g.CDIM)).T + g.CMIN
    obj_cls = keys // np.prod(g.CDIM)
    return obj_cls // 6, obj_cls % 6, xyz


def native_pieces(lr, parent, oi, cls, voxel, mg):
    """Recreate only this parent's source-primitive order and check exact sampler geometry."""
    g = lr.ctx.G
    _, _, vertices, faces, _, _ = lr.ctx.meshes[oi]
    xyz = vertices[faces]
    lo = np.floor(xyz.min(1) / g.cell).astype(int)
    hi = np.floor(xyz.max(1) / g.cell).astype(int)
    e1, e2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    cross = np.cross(e1, e2)
    ax = np.argmax(np.abs(cross), axis=1)
    classifications = 2 * ax + (cross[np.arange(len(ax)), ax] > 0)
    eligible = (classifications == cls) & (np.linalg.norm(cross, axis=1) > 0)
    eligible &= np.all((lo <= voxel) & (hi >= voxel), axis=1)
    single = np.all(lo == hi, axis=1)
    source = np.flatnonzero(eligible & single).tolist()
    result = xyz[source].tolist()
    for face in np.flatnonzero(eligible & ~single):
        for poly in mg.cell_pieces(xyz[face], g.cell):
            if np.array_equal(np.floor(poly.mean(0) / g.cell), voxel):
                for i in range(1, len(poly) - 1):
                    piece = poly[[0, i, i + 1]]
                    if np.linalg.norm(np.cross(piece[1] - piece[0], piece[2] - piece[0])) > 0:
                        source.append(face)
                        result.append(piece)
    start = g.P_TOFF[parent]
    end = start + g.P_TCNT[parent]
    p0 = g.T_V0[start:end]
    expected = np.stack((p0, p0 + g.T_E1[start:end], p0 + g.T_E2[start:end]), axis=1)
    np.testing.assert_allclose(result, expected, atol=2e-12, rtol=0)
    return np.asarray(result), np.asarray(source), xyz, faces


def clip(poly, axis, limit, greater):
    result = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        keep_a = a[axis] >= limit if greater else a[axis] <= limit
        keep_b = b[axis] >= limit if greater else b[axis] <= limit
        if keep_a:
            result.append(a)
        if keep_a != keep_b:
            result.append(a + (b - a) * ((limit - a[axis]) / (b[axis] - a[axis])))
    return np.asarray(result)


def subpieces(pieces, prim, axes, a, b):
    candidates = np.all((pieces[:, :, axes].max(1) >= a) & (pieces[:, :, axes].min(1) <= b), axis=1)
    out, ids = [], []
    for p, face in zip(pieces[candidates], prim[candidates]):
        for k, first, last in zip(axes, a, b):
            p = clip(clip(p, k, first, True), k, last, False)
            if len(p) < 3:
                break
        for j in range(1, len(p) - 1):
            out.append(p[[0, j, j + 1]])
            ids.append(face)
    result = np.asarray(out, np.float64).reshape(-1, 3, 3)
    area = np.linalg.norm(np.cross(result[:, 1]-result[:, 0], result[:, 2]-result[:, 0]), axis=1) * .5
    valid = area > 1e-15
    return result[valid], np.asarray(ids, dtype=np.int32)[valid], area[valid]


def barycentric(p, triangles):
    basis = triangles[:, 1:] - triangles[:, :1]
    delta = p - triangles[:, None, 0]
    return np.einsum("nij,nkj->nki", np.linalg.pinv(basis.transpose(0, 2, 1)), delta)


def segment_overlaps(a, b, axes, low, high):
    t0, t1 = 0., 1.
    for k, lo, hi in zip(axes, low, high):
        direction = b[k] - a[k]
        if abs(direction) <= 1e-12:
            if not lo - 1e-10 <= a[k] <= hi + 1e-10:
                return False
            continue
        t = sorted(((lo-a[k])/direction, (hi-a[k])/direction))
        t0, t1 = max(t0, t[0]), min(t1, t[1])
    return (t1-t0) * np.linalg.norm(b-a) > 1e-9


def components(ids, faces, triangles, axes, low, high):
    edges = defaultdict(list)
    parents = {i: i for i in ids}

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    for i in ids:
        vertices = faces[i]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if segment_overlaps(triangles[i, a], triangles[i, b], axes, low, high):
                edges[tuple(sorted(vertices[[a, b]]))].append(i)
    for chain in edges.values():
        first = root(chain[0])
        for other in chain[1:]:
            parents[root(other)] = first
    return {i: root(i) for i in ids}


def overlapping_layer(point, primitive, tris, ids, axes):
    """Find the farthest genuinely overlapping 2D surface layer at a query."""
    projected = tris[:, :, axes]
    e = projected[:, 1:] - projected[:, :1]
    d = point[axes] - projected[:, 0]
    det = e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]
    keep = np.abs(det) > 1e-16
    denominator = np.where(keep, det, 1.)
    a = (d[:, 0] * e[:, 1, 1] - d[:, 1] * e[:, 1, 0]) / denominator
    b = (e[:, 0, 0] * d[:, 1] - e[:, 0, 1] * d[:, 0]) / denominator
    keep &= (a >= -1e-7) & (b >= -1e-7) & (a + b <= 1 + 1e-7) & (ids != primitive)
    points = tris[:, 0] + (tris[:, 1] - tris[:, 0]) * a[:, None] + (tris[:, 2] - tris[:, 0]) * b[:, None]
    axis = 3 - sum(axes)
    distance = np.where(keep, np.abs(points[:, axis] - point[axis]), 0.)
    if distance.max(initial=0.) < .001:
        return -1, np.zeros(3), 0.
    i = np.lexsort((ids, -distance))[0]
    return ids[i], points[i], distance[i]


def build(lr, q, observed, mg, grid=(8, 8)):
    """Pack area samplers for every occupied evaluation address."""
    g = lr.ctx.G
    bins = q["slot"] % 64
    parent = q["slot"] // 64
    objects, classes, voxels = parent_keys(g)
    row = np.full(len(parent), -1, dtype=np.int32)
    alt_prim = np.full(len(parent), -1, dtype=np.int32)
    alt_uv = np.zeros((len(parent), 2))
    depth = np.zeros(len(parent))
    normal_angle = np.zeros(len(parent))
    disconnected = np.zeros(len(parent), dtype=bool)
    component_count = np.zeros(len(parent), dtype=np.int32)
    bank, columns = [], defaultdict(list)
    start = 0
    good = observed["valid"]
    for pp in np.unique(parent[good]):
        qids = np.flatnonzero((parent == pp) & good)
        oi = objects[pp]
        pieces, original, triangles, faces = native_pieces(lr, pp, oi, classes[pp], voxels[pp], mg)
        lower, upper = pieces.min((0, 1)), pieces.max((0, 1))
        axes = np.argsort(-(upper - lower), kind="stable")[:len(grid)]
        origin = lower[axes].astype(np.float32)
        extent = (upper[axes]-lower[axes]).astype(np.float32)
        widths = np.maximum(extent, 1e-10) / grid
        xyz = q["position"][qids]
        coords = np.clip(np.floor(((xyz[:, axes] - origin) / np.maximum(extent, 1e-10)) * grid).astype(int),
                         0, np.asarray(grid) - 1)
        for cell in np.unique(coords, axis=0):
            chosen = qids[np.all(coords == cell, axis=1)]
            a = np.where(cell == 0, lower[axes], origin + widths * cell)
            b = np.where(cell == np.asarray(grid)-1, upper[axes], origin + widths * (cell + 1))
            parts, ids, area = subpieces(pieces, original, axes, a-1e-12, b+1e-12)
            if not len(parts):
                continue
            cdf = np.cumsum(area) / area.sum()
            uv = barycentric(parts, triangles[ids])
            assert np.isfinite(uv).all()
            bank.append(dict(uv=uv, prim=ids, cdf=cdf))
            for bn in np.unique(bins[chosen]):
                rs = chosen[bins[chosen] == bn]
                row[rs] = len(columns["parent"])
                for key, value in dict(parent=pp, bin=bn, object=oi, start=start, end=start+len(parts),
                                       side=g.PSIDE[pp], area=area.sum()).items():
                    columns[key].append(value)
            start += len(parts)
            if len(grid) != 2:
                continue
            group = components(np.unique(ids), faces, triangles, axes, a, b)
            component_count[chosen] = len(set(group.values()))
            for w in chosen:
                prim = observed["prim"][w]
                alt, alt_pos, z = overlapping_layer(q["position"][w], prim, parts, ids, axes)
                if alt < 0:
                    continue
                alt_prim[w], depth[w] = alt, z
                alt_uv[w] = barycentric(alt_pos[None, None], triangles[alt:alt+1])[0, 0]
                cross = np.cross(triangles[[prim, alt], 1] - triangles[[prim, alt], 0],
                                 triangles[[prim, alt], 2] - triangles[[prim, alt], 0])
                normal_angle[w] = np.rad2deg(np.arccos(np.clip(np.dot(*cross) / np.prod(np.linalg.norm(cross, axis=1)), -1, 1)))
                disconnected[w] = group.get(prim, -1) != group[alt]
    result = {k: np.concatenate([p[k] for p in bank]) for k in ("uv", "prim", "cdf")}
    result.update({k: np.asarray(v) for k, v in columns.items()})
    result.update(row=row, alt_prim=alt_prim, alt_uv=alt_uv, depth=depth, normal_angle=normal_angle,
                  disconnected=disconnected, component_count=component_count)
    return result
