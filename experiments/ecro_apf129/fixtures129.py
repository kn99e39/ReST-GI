"""WL129 synthetic fixtures (numpy geometry; optional Mitsuba scene dicts).

Every generator returns exact piecewise-planar geometry, so a retessellation (different `n` / `pattern`) represents the identical
physical surface and identical geometric normals (face normals; no shading normals are written).
"""
import math
import os
from pathlib import Path

import numpy as np

from carrier129 import Obj


def grid_quad(origin, u, v, nu, nv, pattern='regular', seed=0):
    """Planar parallelogram origin + s u + t v, s, t in [0,1], triangulated on an nu x nv lattice.
    pattern: 'regular' (one diagonal), 'alternate' (alternating diagonals), 'jitter' (interior vertices moved inside the plane)."""
    origin, u, v = (np.asarray(x, np.float64) for x in (origin, u, v))
    s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
    if pattern == 'jitter' and nu > 1 and nv > 1:
        rng = np.random.default_rng(seed)
        js = rng.uniform(-0.3, 0.3, s.shape) / nu; jt = rng.uniform(-0.3, 0.3, t.shape) / nv
        inner = np.zeros_like(s, bool); inner[1:-1, 1:-1] = True
        s = np.where(inner, s + js, s); t = np.where(inner, t + jt, t)
    V = origin + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v
    idx = lambda i, j: i * (nv + 1) + j
    F = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if pattern == 'alternate' and (i + j) % 2:
                F += [[a, b, d], [b, c, d]]
            else:
                F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def merge(parts):
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + off); off += len(v)
    return np.concatenate(V), np.concatenate(F)


def box(center, half, n=1, pattern='regular'):
    """Closed axis-aligned box, outward normals, each face an n x n lattice."""
    c = np.asarray(center, np.float64); h = np.asarray(half, np.float64)
    parts = []
    for ax in range(3):
        for sgn in (-1, 1):
            o = c.copy(); o[ax] += sgn * h[ax]
            a1, a2 = (ax + 1) % 3, (ax + 2) % 3
            u = np.zeros(3); u[a1] = 2 * h[a1]; v = np.zeros(3); v[a2] = 2 * h[a2]
            org = o - u / 2 - v / 2
            if sgn < 0:
                org, u, v = org, v, u                       # flip winding for outward normal
            parts.append(grid_quad(org, u, v, n, n, pattern))
    V, F = merge(parts)
    return weld(V, F)


def weld(V, F, tol=1e-12):
    key = np.round(V / max(tol, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    return V[first], inv[F]


def fold(n_facets=4, length=1.0, width=1.0, angle_deg=30.0, nu=1, nv=1, pattern='regular', origin=(0, 0, 0)):
    """Zigzag folded plate: n_facets planar strips alternately tilted by +-angle about the x axis (exactly piecewise planar)."""
    o = np.asarray(origin, np.float64)
    a = math.radians(angle_deg)
    step = length / n_facets
    pts = [o.copy()]
    for k in range(n_facets):
        sgn = 1 if k % 2 == 0 else -1
        pts.append(pts[-1] + np.array([0.0, sgn * step * math.sin(a), step * math.cos(a)]))
    parts = []
    for k in range(n_facets):
        u = np.array([width, 0.0, 0.0]); v = pts[k + 1] - pts[k]
        parts.append(grid_quad(pts[k], v, u, nv, nu, pattern, seed=k))   # normal = v x u
    V, F = merge(parts)
    return weld(V, F)


# ---------------------------------------------------------------------------------------------------------------- objects
def obj(name, VF, two=False, emit=False):
    V, F = VF
    return Obj(name, V, F, two, emit)


def tess_family(kind, level, pattern):
    """The tessellation-robustness fixtures (Stage H): same physical surface at several triangle densities."""
    if kind == 'plane':
        return [obj('plane', grid_quad((0, 0, 0), (1.3, 0, 0), (0, 0, 0.9), level, level, pattern), two=True)]
    if kind == 'boundary':      # two coplanar objects sharing an edge, different materials
        a = obj('left', grid_quad((0, 0, 0), (0.7, 0, 0), (0, 0, 0.9), level, level, pattern))
        b = obj('right', grid_quad((0.7, 0, 0), (0.6, 0, 0), (0, 0, 0.9), level, level, pattern))
        return [a, b]
    if kind == 'fold':
        return [obj('fold', fold(4, 1.0, 1.0, 30.0, level, level, pattern))]
    raise KeyError(kind)


# ---------------------------------------------------------------------------------------------------------------- Mitsuba
def write_ply(path, V, F):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')         # atomic: concurrent stages may write the same fixture
    with open(tmp, 'wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n'
                 f'property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n').encode())
        f.write(np.asarray(V, '<f4').tobytes())
        rec = np.zeros(len(F), dtype=[('n', 'u1'), ('i', '<i4', 3)])
        rec['n'] = 3; rec['i'] = F
        f.write(rec.tobytes())
    os.replace(tmp, path)
