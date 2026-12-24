"""WL141A synthetic control meshes: (V, F, N, UV) in the object frame, UV None where the control has no unwrap.

The real assets of the batch carry almost no usable unwrap (worklog, UV audit), so the regimes of the atlas that keep
an authored UV are exercised here, on unwraps whose defects are known by construction.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo141"))
import fixtures141 as X


def wave():
    f = lambda x, y: 0.15 * np.sin(2.3 * x) * np.cos(1.7 * y)
    g = lambda x, y: (0.15 * 2.3 * np.cos(2.3 * x) * np.cos(1.7 * y), -0.15 * 1.7 * np.sin(2.3 * x) * np.sin(1.7 * y))
    return f, g


def sheet(n, size, height=None, uv="authored"):
    """Sheet over [0, size]^2 with one of these unwraps:
    authored   UV = (x, y) / size, one island in the unit square
    tiled      UV = (4 x, 1.5 y) / size + (0, 3): outside the unit square, other scales on the two axes
    stretched  the quarter x > 0.75 size is squeezed twelve times along u (another texel density inside one island)
    constant   every vertex at one UV point (no unwrap in effect)
    none       no UV"""
    V, F, N = X.sheet(n, size, height)
    x, y = V[:, 0] / size, V[:, 1] / size
    if uv == "authored":
        UV = np.stack((x, y), 1)
    elif uv == "tiled":
        UV = np.stack((4 * x, 1.5 * y + 3), 1)
    elif uv == "stretched":
        UV = np.stack((np.where(x <= 0.75, x, 0.75 + (x - 0.75) / 12), y), 1)
    elif uv == "constant":
        UV = np.full((len(V), 2), 0.5)
    elif uv == "none":
        UV = None
    else:
        raise ValueError(uv)
    return V, F, N, UV


def stacked(n, size):
    """Flat sheet cut along x = size / 2 into two halves with their own vertices: both halves are unwrapped onto the
    same UV square, the second one mirrored. Two islands that overlap each other completely."""
    V, F, _ = X.sheet(n, size)
    centre = V[F].mean(1)[:, 0]
    right = centre > size / 2
    Va, Fa = V, F[~right]
    Vb, Fb = V.copy(), F[right] + len(V)
    ua = np.stack((2 * Va[:, 0] / size, Va[:, 1] / size), 1)
    ub = np.stack((2 - 2 * Vb[:, 0] / size, Vb[:, 1] / size), 1)            # mirrored: the UV orientation flips
    return np.concatenate((Va, Vb)), np.concatenate((Fa, Fb)), None, np.concatenate((ua, ub))


def spiral(n_long, n_wide, turns=1.1):
    """Flat strip (2 x 0.25) whose unwrap winds around a centre by more than a full turn: one island that lies over
    itself in the UV plane without any fold."""
    xs, ys = np.meshgrid(np.linspace(0, 2.0, n_long + 1), np.linspace(0, 0.25, n_wide + 1), indexing="ij")
    V = np.stack((xs, ys, 0 * xs), -1).reshape(-1, 3)
    idx = lambda i, j: i * (n_wide + 1) + j
    F = np.array([t for i in range(n_long) for j in range(n_wide)
                  for t in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))], np.int64)
    phi = 2 * math.pi * turns * xs / 2.0
    r = 0.3 + 0.2 * ys / 0.25
    UV = np.stack((0.5 + r * np.cos(phi), 0.5 + r * np.sin(phi)), -1).reshape(-1, 2)
    return V, F, None, UV


def torus(R, r, n_major, n_minor, uv=True):
    """Torus about z with exact normals and the unwrap (major angle, minor angle); seam vertices are doubled."""
    V, N, UV, F = [], [], [], []
    for i in range(n_major + 1):
        a = 2 * math.pi * i / n_major
        for j in range(n_minor + 1):
            b = 2 * math.pi * j / n_minor
            n = (math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))
            V.append(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b)))
            N.append(n)
            UV.append((i / n_major, j / n_minor))
    idx = lambda i, j: i * (n_minor + 1) + j
    for i in range(n_major):
        for j in range(n_minor):
            F += [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))]
    return np.array(V), np.array(F, np.int64), np.array(N), (np.array(UV) if uv else None)


def uv_sphere(radius, n_lat, n_lon, uv=True):
    """Sphere with exact normals and the latitude-longitude unwrap (poles on the y axis, seam vertices doubled)."""
    V, UV, F = [], [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            V.append((radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)))
            UV.append((j / n_lon, 1 - i / n_lat))
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * (n_lon + 1) + j, i * (n_lon + 1) + j + 1
            c, d = a + n_lon + 1, b + n_lon + 1
            if i > 0:
                F.append((a, b, c))
            if i < n_lat - 1:
                F.append((b, d, c))
    V, F = np.array(V), np.array(F, np.int64)
    N = V / np.linalg.norm(V, axis=1, keepdims=True)
    tri = V[F]
    flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri.mean(1)).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F, N, (np.array(UV) if uv else None)


def rounded_box(half, radius, n, uv=False):
    """Closed box (half extents ``half``) with all edges and corners rounded by ``radius``: flat faces, quarter-cylinder
    roundings and sphere-octant corners, exact normals, no crease. n: quads per face edge. With uv=True every one of
    the six grids keeps its own planar unwrap (six islands whose seams run along the middle of the roundings)."""
    half = np.asarray(half, float)
    g = np.linspace(-1, 1, n + 1)
    V, N, UV, F = [], [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            base = len(V)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.zeros(3)
                    p[axis], p[a], p[b] = sign, g[i], g[j]
                    q = p * half                                     # on the sharp box
                    inner = np.clip(q, -(half - radius), half - radius)
                    d = q - inner
                    d = d / max(np.linalg.norm(d), 1e-300)
                    V.append(inner + radius * d)
                    N.append(d)
                    UV.append(((axis * 2 + (sign > 0)) * 1.1 + 0.5 * (g[i] + 1), 0.5 * (g[j] + 1)))
            idx = lambda i, j: base + i * (n + 1) + j
            for i in range(n):
                for j in range(n):
                    quad = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
                    quad = quad if sign > 0 else quad[::-1]
                    F += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
    V, N, F = np.array(V), np.array(N), np.array(F, np.int64)
    # weld the shared border vertices of the six grids so the mesh is closed (the unwrap keeps its own copies)
    if not uv:
        key = np.round(V / (1e-9 * float(half.max()))).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        V, N, F = V[first], N[first], np.asarray(inverse).reshape(-1)[F]
        return V, F, N, None
    return V, F, N, np.array(UV)


def controls():
    """name -> dict(surfaces=[(id, (V, F, N, UV), two_sided)], size, scale, extent, expect) for run_controls.py.
    ``expect`` names the regime the unwrap is built to land in."""
    w = wave()
    s8 = X.sheet(8, 1.0)
    add = lambda mesh: tuple(mesh) + (None,)

    def turned(mesh):                                       # the same mesh modelled at an angle to the object axes
        V, F, N, UV = mesh
        Q = X.rotation((1.0, 2.0, 3.0), 0.9)
        return V @ Q.T, F, None if N is None else N @ Q.T, UV
    return {
        "U1 flat sheet, authored unwrap": dict(surfaces=[("s", sheet(8, 1.0), False)], size=0.25, scale=1.0, extent=1.0, expect="uv"),
        "U2 smooth open surface, authored unwrap": dict(surfaces=[("s", sheet(48, 1.5, w), False)], size=0.25, scale=1.0, extent=1.5, expect="uv"),
        "U3 tiled unwrap, unequal axes": dict(surfaces=[("s", sheet(48, 1.5, w, "tiled"), False)], size=0.25, scale=1.0, extent=1.5, expect="uv"),
        "U4 torus, periodic unwrap": dict(surfaces=[("s", torus(0.6, 0.25, 96, 48), False)], size=0.25, scale=1.0, extent=0.85, expect="uv"),
        "U5 sphere, latitude-longitude unwrap": dict(surfaces=[("s", uv_sphere(0.5, 64, 128), False)], size=0.25, scale=1.0, extent=0.5, expect="uv_part"),
        "U6 unwrap with a squeezed quarter": dict(surfaces=[("s", sheet(48, 1.5, w, "stretched"), False)], size=0.25, scale=1.0, extent=1.5, expect="uv_part"),
        "U7 two islands stacked, one mirrored": dict(surfaces=[("s", stacked(8, 1.0), False)], size=0.25, scale=1.0, extent=1.0, expect="uv"),
        "U8 island over itself (spiral)": dict(surfaces=[("s", spiral(64, 8), False)], size=0.25, scale=1.0, extent=2.0, expect="geometry"),
        "U9 constant UV": dict(surfaces=[("s", sheet(48, 1.5, w, "constant"), False)], size=0.25, scale=1.0, extent=1.5, expect="geometry"),
        "U10 rounded box, six planar islands": dict(surfaces=[("s", rounded_box((0.6, 0.35, 0.4), 0.08, 48, True), False)], size=0.25, scale=1.0, extent=0.6, expect="uv"),
        "G1 flat sheet, scaled pose": dict(surfaces=[("s", add(s8), False)], size=0.25, scale=1.7, extent=1.0, expect="geometry"),
        "G2 closed smooth (icosphere)": dict(surfaces=[("s", add(X.icosphere(4, 0.5)), False)], size=0.25, scale=1.0, extent=0.5, expect="geometry"),
        "G3 creases (cube)": dict(surfaces=[("s", add(X.cube(0.35)), False)], size=0.35, scale=1.0, extent=0.35, expect="geometry"),
        "G4 creased rims (capped cylinder)": dict(surfaces=[("s", add(X.cylinder(0.35, 0.8)), False)], size=0.25, scale=1.0, extent=0.4, expect="geometry"),
        "G5 rounded box, no unwrap": dict(surfaces=[("s", rounded_box((0.6, 0.35, 0.4), 0.08, 48), False)], size=0.25, scale=1.0, extent=0.6, expect="geometry"),
        "G6 two surfaces sharing an edge": dict(surfaces=[("a", add(X.sheet(8, 1.0)), False), ("b", add(X.sheet(8, 1.0, origin=(1.0, 0.0, 0.0))), False)],
                                                size=0.25, scale=1.0, extent=1.0, expect="geometry"),
        "G7 two-sided sheet": dict(surfaces=[("s", add(s8), True)], size=0.25, scale=1.0, extent=1.0, expect="geometry"),
        "G8 two layers in one mesh": dict(surfaces=[("s", add(X.layers(8, 1.0, 0.05)), False)], size=0.25, scale=1.0, extent=1.0, expect="geometry"),
        "G9 rounded box modelled at an angle": dict(surfaces=[("s", turned(rounded_box((0.6, 0.35, 0.4), 0.08, 48)), False)], size=0.25, scale=1.0,
                                                    extent=0.8, expect="geometry"),
    }
