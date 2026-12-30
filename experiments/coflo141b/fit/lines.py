"""Smooth lines on a triangle mesh: averages of surface functions and triangles split along their level lines.

The atlas (coflo.geometry.atlas) decides per triangle whether a surface is flat or curved and which way it faces. The
lines between such regions would run along triangle edges. Here the decision is averaged over the surface into a function
that is linear on every triangle, and the triangles its level line passes through are split along that line. The new
triangles lie in the plane of their parent and take their vertex attributes by linear interpolation, so the surface, its
normals and its texture coordinates are those of the given mesh.

A *node* is a vertex of the mesh on one side of a physical crease (the corners that meet there, joined across smooth
edges); functions are given by their node values. Arrays are numpy, float64.
"""

import math
import warnings

import numpy as np
import torch

_NEXT = np.array([1, 2, 0])


def surface_average(points, area, node, value, length, steps=4, tolerance=1e-9, most=5000):
    """Averages of per-triangle values over the surface: heat flow for the time that gives a Gaussian of standard
    deviation ``length`` (a number, or one of every triangle) in the plane (linear finite elements, implicit steps), so the result follows the metric of the
    surface and not the shape of its triangles.

    points [T, 3, 3], area [T] (0: the triangle does not count), node [T, 3], value [T, k]. Returns node values [n, k]."""
    n, on = int(node.max()) + 1, area > 0
    rows, cols, entries = [], [], []
    for k in range(3):
        i, j, o = k, (k + 1) % 3, (k + 2) % 3
        u, v = points[:, i] - points[:, o], points[:, j] - points[:, o]
        w = np.where(on, (u * v).sum(1) / np.maximum(4 * area, 1e-300), 0.0)       # half the cotangent of the angle at o
        a, b = node[:, i], node[:, j]
        rows += [a, b, a, b]
        cols += [b, a, a, b]
        entries += [-w, -w, w, w]
    corner = np.repeat(np.where(on, area, 0.0) / 3, 3)
    mass = np.bincount(node.ravel(), corner, n)
    mass = np.maximum(mass, 1e-14 * mass.max())
    rows, cols = np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)])
    entries = np.concatenate([np.broadcast_to(np.square(length), area.shape) / (2 * steps) * e for e in entries] + [mass])
    key, inverse = np.unique(rows * n + cols, return_inverse=True)
    entries = np.bincount(np.asarray(inverse).reshape(-1), entries, len(key))
    start = np.concatenate(([0], np.cumsum(np.bincount(key // n, minlength=n))))
    with warnings.catch_warnings():                       # torch marks the compressed format as beta; its product is the fast one
        warnings.simplefilter("ignore", UserWarning)
        A = torch.sparse_csr_tensor(torch.as_tensor(start), torch.as_tensor(key % n), torch.as_tensor(entries), (n, n))
    diagonal = torch.as_tensor(entries[key // n == key % n])[:, None]
    weight = torch.as_tensor(mass)[:, None]
    load = torch.as_tensor(np.stack([np.bincount(node.ravel(), corner * np.repeat(value[:, k], 3), n)
                                     for k in range(value.shape[1])], 1))
    x = load / weight
    for _ in range(steps):                                # conjugate gradients, one column per function
        r = load - A @ x
        z = r / diagonal
        p, rz = z.clone(), (r * z).sum(0)
        goal = tolerance ** 2 * (load * load / diagonal).sum(0).clamp_min(1e-300)
        for _ in range(most):
            live = rz > goal
            if not bool(live.any()):
                break
            q = A @ p
            alpha = torch.where(live, rz / (p * q).sum(0).clamp_min(1e-300), torch.zeros_like(rz))
            x = x + alpha * p
            r = r - alpha * q
            z = r / diagonal
            new = (r * z).sum(0)
            p = z + torch.where(live, new / rz.clamp_min(1e-300), torch.zeros_like(rz)) * p
            rz = torch.where(live, new, rz)
        load = weight * x
    return x.numpy()


def carry(value, new):
    """Node values [n, k] with those of the nodes a split added."""
    if new is None:
        return value
    a, b, t = new
    return np.concatenate((value, (1 - t)[:, None] * value[a] + t[:, None] * value[b]))


def split_triangles(mesh, node, f, want=None, keep=None, longest=math.inf, snap=0.08):
    """Splits triangles along the zero line of the function with node values ``f``.

    mesh: dict of vertex attributes ``X`` and optionally ``N``, ``UV`` (or None), and faces ``F``. An edge is cut where f
    changes sign on it, if it borders a triangle of ``want`` [T], ``keep(a, b, t)`` holds at the crossing (nodes a, b,
    fraction t) and it is not longer than ``longest``; both of its triangles are split, so no gap opens. A line that
    passes an edge within ``snap`` of a vertex goes through the vertex. Returns (mesh, node, parent, new): the parent of
    every triangle, and for ``carry`` the nodes and fraction of every added node (None: nothing was split)."""
    F = mesh["F"]
    T, n, nv = len(F), int(node.max()) + 1, len(mesh["X"])
    P = mesh["X"][F]
    a, b = node, node[:, _NEXT]
    allowed = np.linalg.norm(P - P[:, _NEXT], axis=2) <= longest
    if want is not None:
        _, edge = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True)
        edge = np.asarray(edge).reshape(T, 3)
        allowed &= np.bincount(edge.ravel(), np.repeat(want, 3))[edge] > 0

    def crossings(f):
        fa, fb = f[a], f[b]
        c = (fa * fb < 0) & allowed
        t = np.where(c, fa / np.where(c, fa - fb, 1.0), 0.0)
        return (c if keep is None else c & keep(a, b, t)), t

    c, t = crossings(f)
    f = f.copy()
    f[np.concatenate((a[c & (t < snap)], b[c & (t > 1 - snap)]))] = 0.0
    c, t = crossings(f)
    if not c.any():
        return mesh, node, np.arange(T), None
    # the added vertices, one per cut edge and pair of its vertices, interpolated in one direction for both triangles
    va, vb, na, nb, t = F[c], F[:, _NEXT][c], a[c], b[c], t[c]
    turn = na > nb
    va, vb, na, nb, t = (np.where(turn, vb, va), np.where(turn, va, vb), np.where(turn, nb, na), np.where(turn, na, nb),
                         np.where(turn, 1 - t, t))
    _, v_first, v_index = np.unique(va * nv + vb, return_index=True, return_inverse=True)
    _, n_first, n_index = np.unique(na * n + nb, return_index=True, return_inverse=True)
    # one fraction per added node, so the copies of a vertex at a texture seam stay in one place
    t = t[n_first][np.asarray(n_index).reshape(-1)]
    out = dict(mesh)
    s = t[v_first][:, None]
    for name in ("X", "N", "UV"):
        if mesh.get(name) is not None:
            out[name] = np.concatenate((mesh[name], (1 - s) * mesh[name][va[v_first]] + s * mesh[name][vb[v_first]]))
    e_vertex, e_node = np.full((T, 3), -1, np.int64), np.full((T, 3), -1, np.int64)
    e_vertex[c], e_node[c] = nv + np.asarray(v_index).reshape(-1), n + np.asarray(n_index).reshape(-1)
    cuts = c.sum(1)                                       # a linear function crosses at most two edges
    whole = np.nonzero(cuts == 0)[0]
    faces, nodes, parent = [F[whole]], [node[whole]], [whole]

    def add(rows, *corners):
        faces.append(np.stack([x[0] for x in corners], 1))
        nodes.append(np.stack([x[1] for x in corners], 1))
        parent.append(rows)

    for k in range(3):
        corner = lambda j, r: (F[r, j % 3], node[r, j % 3])
        middle = lambda j, r: (e_vertex[r, j % 3], e_node[r, j % 3])
        r = np.nonzero((cuts == 1) & c[:, k])[0]
        add(r, corner(k, r), middle(k, r), corner(k + 2, r))
        add(r, middle(k, r), corner(k + 1, r), corner(k + 2, r))
        r = np.nonzero((cuts == 2) & ~c[:, k])[0]         # corner k + 2 is on its own side
        add(r, middle(k + 1, r), corner(k + 2, r), middle(k + 2, r))
        quad = corner(k, r), corner(k + 1, r), middle(k + 1, r), middle(k + 2, r)
        d = [((out["X"][quad[i][0]] - out["X"][quad[i + 2][0]]) ** 2).sum(1) for i in (0, 1)]
        for rows, fans in ((d[0] <= d[1], ((0, 1, 2), (0, 2, 3))), (d[0] > d[1], ((0, 1, 3), (1, 2, 3)))):
            for fan in fans:
                add(r[rows], *((quad[i][0][rows], quad[i][1][rows]) for i in fan))
    parent = np.concatenate(parent)
    order = np.argsort(parent, kind="stable")
    out["F"] = np.concatenate(faces)[order]
    return out, np.concatenate(nodes)[order], parent[order], (na[n_first], nb[n_first], t[n_first])
