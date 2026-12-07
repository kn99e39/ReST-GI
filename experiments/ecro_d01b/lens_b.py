"""WL119B (D01B) lens fixture geometry: a symmetric biconvex lens (two spherical caps + a cylindrical rim), its triangle mesh with
exact analytic vertex normals (PLY), the analytic surface it approximates and its patch layout. numpy only.

Lens (fixed before any evidence; design exploration in the session scratchpad, numpy ray trace only, no renderer):
  radius of curvature R = 0.42 m on both faces, aperture radius ra = 0.20 m, edge (rim) thickness 0.01 m, IOR 1.5 (glass) /
  1.0 (index-matched control) / Lambert 0.5 (opaque control); axis +y; centre (0.45, 0.70, -0.60), directly below the WL119A
  fixture light (0.45, 1.65, -0.60). sag = R - sqrt(R^2 - ra^2) = 0.0507 m, centre thickness 0.1114 m.
  The paraxial image of the light lies near the floor: focal spot r50 ~ 0.08 m, ~8x geometric concentration, a shadow annulus.
Faces of a lens at centre c (local q = p - c):
  top cap     sphere centre c + (0, half - R, 0), q.y >= +edge/2 (convex towards +y, i.e. towards the light)
  bottom cap  sphere centre c - (0, half - R, 0), q.y <= -edge/2
  rim         cylinder radius ra, |q.y| <= edge/2
with half = sag + edge / 2.
Mesh (MESH_VERSION 2): per cap MESH_RINGS rings uniform in the polar angle theta about the cap's sphere centre (radial facets
R theta_max / MESH_RINGS = 2.17 mm everywhere, so the pole fan is as fine as the rest) x MESH_SEG segments; rim MESH_RIM_BANDS bands;
vertices are split at the two rim creases, so each face carries its own exact normals. Faces are ordered top, bottom, rim (face ranges
returned), so a hit's primitive index identifies its face. Facet tilt against the analytic normals at the facet's vertices (float32
vertices, as written to the PLY): <= 0.27 deg on the caps (selftest asserts <= MESH_CAP_TILT_MAX_DEG = 0.3 deg); 0.47 deg on the rim
(half the 360 / MESH_SEG azimuthal step). Version 1 (rings uniform in 1 - cos theta, equal area) had a 21 mm pole fan with facet tilts up
to 1.44 deg (8448 cap facets above 0.3 deg); it was replaced before the freeze, and the version is part of the PLY file name, so no
cached version-1 PLY is reused.
Patch layout ('L72' at level 1): per cap NR equal-area rings x NS sectors, rim NRIM sectors x 1 band; level l multiplies rings,
sectors and rim bands by l (l = 4 gives the SPR-like refinement). Patch frame: n at the patch centre (analytic), t from the world axis
least aligned with n (as the D01 sphere patches), b = n x t.
"""
import math, os
from pathlib import Path
import numpy as np

R_CURV = 0.42
R_AP = 0.20
EDGE = 0.01
LENS_C = (0.45, 0.70, -0.60)
LENS_C_MOVED = (0.60, 0.70, -0.60)          # rigid edit: +0.15 m along x (light, room and cameras unchanged)
NR, NS, NRIM = 4, 8, 8
MESH_RINGS, MESH_SEG, MESH_RIM_BANDS = 96, 384, 4
MESH_VERSION = 2                            # 2: cap rings uniform in theta (1: uniform in 1 - cos theta); part of the PLY file name
MESH_CAP_TILT_MAX_DEG = 0.3                 # selftest: max cap facet tilt against the analytic vertex normals

SAG = R_CURV - math.sqrt(R_CURV ** 2 - R_AP ** 2)
HALF = SAG + EDGE / 2
COS_TMAX = math.sqrt(R_CURV ** 2 - R_AP ** 2) / R_CURV        # cos of the cap's polar half-angle (about its own sphere centre)
THETA_MAX = math.acos(COS_TMAX)                               # the cap's polar half-angle (rad)
CAP_AREA = 2 * math.pi * R_CURV ** 2 * (1 - COS_TMAX)
RIM_AREA = 2 * math.pi * R_AP * EDGE


def cap_centres(c):
    c = np.asarray(c, np.float64)
    return c + np.array([0.0, HALF - R_CURV, 0.0]), c - np.array([0.0, HALF - R_CURV, 0.0])


def cap_point(c, top, u, phi):
    """Point and outward normal on a cap from u = (1 - cos theta) / (1 - cos theta_max) in [0, 1] (uniform in area) and azimuth phi."""
    ct, cb = cap_centres(c)
    cos_t = 1.0 - np.asarray(u) * (1.0 - COS_TMAX)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))
    sgn = 1.0 if top else -1.0
    n = np.stack([sin_t * np.cos(phi), sgn * cos_t, sin_t * np.sin(phi)], -1)
    return (ct if top else cb) + R_CURV * n, n


def rim_point(c, v, phi):
    """Point and outward normal on the rim from v in [0, 1] (along y, uniform in area) and azimuth phi."""
    c = np.asarray(c, np.float64)
    y = (np.asarray(v) - 0.5) * EDGE
    n = np.stack([np.cos(phi), np.zeros_like(np.asarray(phi, np.float64) + 0 * y), np.sin(phi)], -1)
    return c + np.stack([R_AP * np.cos(phi), y + 0 * phi, R_AP * np.sin(phi)], -1), n


def mesh(c, rings=MESH_RINGS, seg=MESH_SEG, bands=MESH_RIM_BANDS):
    """(V [nv, 3], N [nv, 3], F [nf, 3] int32, face_ranges {'top': (a, b), 'bottom': ..., 'rim': ...}) of the lens at centre c.
    Cap vertex rings are uniform in the polar angle theta (ring k at theta_max * k / rings; the last ring is the rim crease).
    Triangles are wound so that their geometric normal agrees with the outward analytic normal."""
    V, N, F = [], [], []
    ranges = {}

    def add_cap(top):
        base = sum(len(v) for v in V)
        phi = -math.pi + 2 * math.pi * np.arange(seg) / seg
        pts, nrm = [], []
        p0, n0 = cap_point(c, top, 0.0, 0.0)
        pts.append(p0[None]); nrm.append(n0[None])                                   # pole vertex
        for k in range(1, rings + 1):
            u = 1.0 if k == rings else (1.0 - math.cos(THETA_MAX * k / rings)) / (1.0 - COS_TMAX)   # theta_k = theta_max k / rings
            p, n = cap_point(c, top, np.full(seg, u), phi)
            pts.append(p); nrm.append(n)
        P = np.concatenate(pts); Nn = np.concatenate(nrm)
        tri = []
        ring = lambda k, j: 1 + (k - 1) * seg + (j % seg)
        for j in range(seg):                                                          # pole fan
            tri.append((0, ring(1, j), ring(1, j + 1)))
        for k in range(1, rings):
            for j in range(seg):
                a, b, cc, d = ring(k, j), ring(k, j + 1), ring(k + 1, j), ring(k + 1, j + 1)
                tri += [(a, cc, d), (a, d, b)]
        T = np.array(tri, np.int64)
        # orient: geometric normal along the analytic outward normal
        g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        flip = (g * Nn[T].mean(1)).sum(1) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
        V.append(P); N.append(Nn); F.append(T + base)
        return len(T)

    def add_rim():
        base = sum(len(v) for v in V)
        phi = -math.pi + 2 * math.pi * np.arange(seg) / seg
        P, Nn = [], []
        for k in range(bands + 1):
            p, n = rim_point(c, np.full(seg, k / bands), phi)
            P.append(p); Nn.append(n)
        P = np.concatenate(P); Nn = np.concatenate(Nn)
        idx = lambda k, j: k * seg + (j % seg)
        tri = []
        for k in range(bands):
            for j in range(seg):
                a, b, cc, d = idx(k, j), idx(k, j + 1), idx(k + 1, j), idx(k + 1, j + 1)
                tri += [(a, cc, d), (a, d, b)]
        T = np.array(tri, np.int64)
        g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        flip = (g * Nn[T].mean(1)).sum(1) < 0
        T[flip] = T[flip][:, [0, 2, 1]]
        V.append(P); N.append(Nn); F.append(T + base)
        return len(T)

    nt = add_cap(True); nb = add_cap(False); nr = add_rim()
    ranges = {'top': (0, nt), 'bottom': (nt, nt + nb), 'rim': (nt + nb, nt + nb + nr)}
    return (np.concatenate(V).astype(np.float64), np.concatenate(N).astype(np.float64), np.concatenate(F).astype(np.int32), ranges)


def write_ply(path, V, N, F, normals=False):
    """Binary little-endian PLY with float32 positions (vertex normals only if normals=True) and uint32 triangle indices (Mitsuba
    'ply'). The WL119B lens is FLAT-SHADED (normals=False): Mitsuba uses the facet normals, so refraction is exact for the polyhedron
    and radiance (path, Q) and importance (ptracer, photons) transport are reciprocal. Facet tilt against the analytic surface at
    96 x 384 (cap rings uniform in theta: radial facets 2.17 mm, azimuthal <= 3.3 mm at the rim): <= 0.27 deg on the caps (asserted
    <= 0.3 deg in selftest), 0.47 deg on the rim facets. The file is written to a per-process temporary name and renamed atomically,
    so concurrent writers of the same PLY never share a temporary file."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    props = 'property float x\nproperty float y\nproperty float z\n'
    if normals:
        props += 'property float nx\nproperty float ny\nproperty float nz\n'
    hdr = ('ply\nformat binary_little_endian 1.0\n' + f'element vertex {len(V)}\n' + props +
           f'element face {len(F)}\nproperty list uchar uint vertex_indices\nend_header\n').encode('ascii')
    vert = (np.concatenate([V, N], 1) if normals else np.asarray(V)).astype('<f4')
    face = np.zeros(len(F), dtype=[('n', 'u1'), ('i', '<u4', (3,))])
    face['n'] = 3; face['i'] = F.astype('<u4')
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        f.write(hdr); f.write(vert.tobytes()); f.write(face.tobytes())
    tmp.replace(path)


def ply_path(root, c):
    """Deterministic PLY file name of a lens at centre c (the mesh depends only on c, the module constants and MESH_VERSION)."""
    tag = '_'.join(f'{v:+.4f}' for v in c).replace('+', 'p').replace('-', 'm').replace('.', 'd')
    return Path(root) / 'lens' / f'lens_flat_v{MESH_VERSION}_{tag}_{MESH_RINGS}x{MESH_SEG}x{MESH_RIM_BANDS}.ply'


def ensure_ply(root, c):
    p = ply_path(root, c)
    if not p.exists():
        V, N, F, _ = mesh(c)
        write_ply(p, V, N, F)
    return p


PLATE_R_IN, PLATE_R_OUT = R_AP + 0.005, 0.70   # LZ_P: opaque black annular plate around the lens at its mid-plane


def plate_mesh(c, seg=MESH_SEG):
    """Flat annulus (inner PLATE_R_IN, outer PLATE_R_OUT) at the lens mid-plane y = c.y: a pure occluder (black, no patches) that leaves
    the lens aperture as the only opening, so that the floor under the lens is lit only through the lens (LZ_P)."""
    c = np.asarray(c, np.float64)
    phi = -math.pi + 2 * math.pi * np.arange(seg) / seg
    inner = c + np.stack([PLATE_R_IN * np.cos(phi), np.zeros(seg), PLATE_R_IN * np.sin(phi)], 1)
    outer = c + np.stack([PLATE_R_OUT * np.cos(phi), np.zeros(seg), PLATE_R_OUT * np.sin(phi)], 1)
    V = np.concatenate([inner, outer]); N = np.tile([0.0, 1.0, 0.0], (2 * seg, 1))
    tri = []
    for j in range(seg):
        a, b, cc, d = j, (j + 1) % seg, seg + j, seg + (j + 1) % seg
        tri += [(a, cc, d), (a, d, b)]
    return V, N, np.array(tri, np.int32)


def ensure_plate_ply(root, c):
    tag = '_'.join(f'{v:+.4f}' for v in c).replace('+', 'p').replace('-', 'm').replace('.', 'd')
    p = Path(root) / 'lens' / f'plate_{tag}_{MESH_SEG}.ply'
    if not p.exists():
        V, N, F = plate_mesh(c)
        write_ply(p, V, N, F)
    return p


def face_ranges():
    nt = MESH_SEG + 2 * MESH_SEG * (MESH_RINGS - 1)
    return {'top': (0, nt), 'bottom': (nt, 2 * nt), 'rim': (2 * nt, 2 * nt + 2 * MESH_SEG * MESH_RIM_BANDS)}


# ------------------------------------------------------------------------------------------------ patch layout
def grid(level=1):
    """(rings, sectors, rim sectors, rim bands) at a refinement level."""
    return NR * level, NS * level, NRIM * level, level


def patches(c, level=1):
    """Patch list of the lens at centre c: dicts with surf (0 top, 1 bottom, 2 rim), i1 (ring or band), i2 (sector), c (centre point),
    n (centre normal), t, b, area. Order: top (ring-major), bottom, rim (band-major)."""
    nr, ns, nrim, nb = grid(level)
    out = []

    def frame(n):
        ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
        return t, np.cross(n, t)
    for surf, top in ((0, True), (1, False)):
        for ir in range(nr):
            for js in range(ns):
                u = (ir + 0.5) / nr; ph = -math.pi + 2 * math.pi * (js + 0.5) / ns
                p, n = cap_point(c, top, u, ph)
                t, b = frame(n)
                out.append(dict(surf=surf, i1=ir, i2=js, c=p, n=n, t=t, b=b, area=CAP_AREA / (nr * ns)))
    for ib in range(nb):
        for js in range(nrim):
            v = (ib + 0.5) / nb; ph = -math.pi + 2 * math.pi * (js + 0.5) / nrim
            p, n = rim_point(c, v, ph)
            t, b = frame(n)
            out.append(dict(surf=2, i1=ib, i2=js, c=p, n=n, t=t, b=b, area=RIM_AREA / (nrim * nb)))
    return out


def n_patches(level=1):
    nr, ns, nrim, nb = grid(level)
    return 2 * nr * ns + nrim * nb


def locate_np(c, p, surf, level=1):
    """numpy reference of the patch lookup: points p [n, 3] on face surf [n] (0 top, 1 bottom, 2 rim) -> patch index within the lens."""
    nr, ns, nrim, nb = grid(level)
    ct, cb = cap_centres(c)
    p = np.asarray(p, np.float64); surf = np.asarray(surf)
    ph = np.arctan2(p[:, 2] - c[2], p[:, 0] - c[0])
    js = np.clip(np.floor((ph + math.pi) * ns / (2 * math.pi)), 0, ns - 1).astype(np.int64)
    jr = np.clip(np.floor((ph + math.pi) * nrim / (2 * math.pi)), 0, nrim - 1).astype(np.int64)
    out = np.zeros(len(p), np.int64)
    for s, cc, sg in ((0, ct, 1.0), (1, cb, -1.0)):
        m = surf == s
        if m.any():
            cos_t = np.clip(sg * (p[m, 1] - cc[1]) / R_CURV, -1, 1)
            u = (1 - cos_t) / (1 - COS_TMAX)
            ir = np.clip(np.floor(u * nr), 0, nr - 1).astype(np.int64)
            out[m] = s * nr * ns + ir * ns + js[m]
    m = surf == 2
    if m.any():
        v = (p[m, 1] - c[1]) / EDGE + 0.5
        ib = np.clip(np.floor(v * nb), 0, nb - 1).astype(np.int64)
        out[m] = 2 * nr * ns + ib * nrim + jr[m]
    return out


def facet_tilt_deg(V, N, F):
    """Per facet: the largest angle (deg) between the facet's geometric normal and the analytic normals N at its three vertices."""
    g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.einsum('fj,fkj->fk', g, N[F]).min(1), -1.0, 1.0)))


def selftest():
    """Mesh / layout checks (numpy): face counts, closedness (every edge shared by two faces), outward orientation, area vs analytic,
    max facet tilt against the analytic vertex normals on the float32 vertices of the PLY (asserted: caps <= MESH_CAP_TILT_MAX_DEG; the
    rim value, half the azimuthal step, is reported), patch areas, lookup of patch centres."""
    c = np.array(LENS_C)
    V, N, F, rg = mesh(c)
    assert rg == face_ranges(), (rg, face_ranges())
    tilt = facet_tilt_deg(V.astype(np.float32).astype(np.float64), N, F)          # the PLY stores float32 positions
    cap_tilt = float(tilt[rg['top'][0]:rg['bottom'][1]].max()); rim_tilt = float(tilt[rg['rim'][0]:rg['rim'][1]].max())
    assert cap_tilt <= MESH_CAP_TILT_MAX_DEG, f'cap facet tilt {cap_tilt:.4f} deg > {MESH_CAP_TILT_MAX_DEG} deg'
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    a_top = area[rg['top'][0]:rg['top'][1]].sum(); a_rim = area[rg['rim'][0]:rg['rim'][1]].sum()
    # volume by divergence theorem (closed surface): positive and close to the analytic lens volume
    vol = (np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))).sum() / 6.0
    cap_vol = math.pi * SAG ** 2 * (3 * R_CURV - SAG) / 3
    vol_an = 2 * cap_vol + math.pi * R_AP ** 2 * EDGE
    # closedness: vertices at the rim creases are duplicated per face, so check closedness on welded positions
    key = np.round(V / 1e-9).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    Fw = inv.reshape(-1)[F]
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    e.sort(1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    P = patches(c)
    pa = np.array([p['area'] for p in P])
    surf = np.array([p['surf'] for p in P]); pc = np.array([p['c'] for p in P])
    look = locate_np(c, pc, surf)
    return {'faces': int(len(F)), 'verts': int(len(V)), 'top_area_rel_err': float(a_top / CAP_AREA - 1),
            'rim_area_rel_err': float(a_rim / RIM_AREA - 1), 'volume_rel_err': float(vol / vol_an - 1),
            'closed_edges_all_shared_twice': bool((cnt == 2).all()), 'n_patches': len(P),
            'patch_area_sum_rel_err': float(pa.sum() / (2 * CAP_AREA + RIM_AREA) - 1), 'centre_lookup_ok': bool((look == np.arange(len(P))).all()),
            'sag': SAG, 'centre_thickness': 2 * HALF, 'mesh_version': MESH_VERSION, 'cap_facet_tilt_max_deg': cap_tilt,
            'cap_facet_tilt_bound_deg': MESH_CAP_TILT_MAX_DEG, 'rim_facet_tilt_max_deg': rim_tilt,
            'cap_radial_facet_mm': 1e3 * R_CURV * THETA_MAX / MESH_RINGS}


if __name__ == '__main__':
    import json
    print(json.dumps(selftest(), indent=1))
