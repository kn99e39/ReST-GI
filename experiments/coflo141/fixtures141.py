"""WL141 synthetic geometry fixtures (object-frame triangle meshes with exact vertex normals where smooth)."""
import numpy as np


def icosphere(level, radius=1.0):
    """Subdivided icosahedron on the sphere of the given radius: (vertices [V, 3], faces [F, 3], normals [V, 3])."""
    t = (1 + 5 ** .5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache, G = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            G += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = G
    N = np.array(V)
    return N * radius, np.array(F, np.int64), N.copy()


def rotation(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rigid(R=None, t=(0, 0, 0)):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = t
    return M


def sheet(n, size, height=None, origin=(0.0, 0.0, 0.0)):
    """Open sheet over [0, size]^2 (+z is the front): (V, F, N). Flat with face normals (N None), or a height field
    z = height(x, y) with exact vertex normals when ``height`` = (function, gradient function)."""
    xs, ys = np.meshgrid(np.linspace(0, size, n + 1), np.linspace(0, size, n + 1), indexing="ij")
    z = 0 * xs if height is None else height[0](xs, ys)
    V = np.stack((xs, ys, z), -1).reshape(-1, 3) + np.asarray(origin, float)
    idx = lambda i, j: i * (n + 1) + j
    F = np.array([t for i in range(n) for j in range(n)
                  for t in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))], np.int64)
    N = None
    if height is not None:
        gx, gy = height[1](xs, ys)
        N = np.stack((-gx, -gy, np.ones_like(gx)), -1).reshape(-1, 3)
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
    return V, F, N


def cube(half):
    """Closed cube with outward winding and face normals: (V, F, None)."""
    V = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)], np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return V, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int64), None


def cylinder(radius, height, segments=96, rings=24):
    """Closed capped cylinder about z: smooth side (radial vertex normals), flat caps, vertices split at the rims, so
    the rims are creases of the shading normal: (V, F, N)."""
    ang = 2 * np.pi * np.arange(segments) / segments
    c, s = np.cos(ang), np.sin(ang)
    V, N, F = [], [], []
    for k in range(rings + 1):                                   # side
        z = -height / 2 + height * k / rings
        V += [(radius * c[j], radius * s[j], z) for j in range(segments)]
        N += [(c[j], s[j], 0.0) for j in range(segments)]
    sid = lambda k, j: k * segments + j % segments
    for k in range(rings):
        for j in range(segments):
            F += [(sid(k, j), sid(k, j + 1), sid(k + 1, j + 1)), (sid(k, j), sid(k + 1, j + 1), sid(k + 1, j))]
    for sign in (-1.0, 1.0):                                     # caps: concentric rings to keep the triangles regular
        base = len(V)
        levels = 8
        V.append((0.0, 0.0, sign * height / 2)); N.append((0.0, 0.0, sign))
        for r in range(1, levels + 1):
            V += [(radius * r / levels * c[j], radius * r / levels * s[j], sign * height / 2) for j in range(segments)]
            N += [(0.0, 0.0, sign)] * segments
        cid = lambda r, j: base + 1 + (r - 1) * segments + j % segments
        for j in range(segments):
            tri = (base, cid(1, j), cid(1, j + 1))
            F.append(tri if sign > 0 else tri[::-1])
        for r in range(1, levels):
            for j in range(segments):
                a, b = (cid(r, j), cid(r + 1, j), cid(r + 1, j + 1)), (cid(r, j), cid(r + 1, j + 1), cid(r, j + 1))
                F += [a, b] if sign > 0 else [a[::-1], b[::-1]]
    return np.array(V, np.float64), np.array(F, np.int64), np.array(N, np.float64)


def layers(n, size, gap):
    """One mesh of two parallel flat sheets ``gap`` apart, both facing +z: (V, F, None)."""
    V0, F0, _ = sheet(n, size)
    V1 = V0 + np.array([0.0, 0.0, gap])
    return np.concatenate((V0, V1)), np.concatenate((F0, F0 + len(V0))), None
