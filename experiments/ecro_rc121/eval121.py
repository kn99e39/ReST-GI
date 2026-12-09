"""WL121: workloads, light sets, ROIs, held-out query points, camera reads and the debiased metric (no renderer import)."""
import math, zlib
import numpy as np
import torch
import geom121 as G
from geom121 import DT, DEV, C, LB

# ------------------------------------------------------------------------------------------------ workloads
OBJECTS = {
    # name: (shape, centre, kind, input levels of G and C, primary C level)
    'S': ('sphere', C.FIX_SPHERE_C, 'diel', ('E', 'S', 'F'), 'F'),
    'LZ': ('lens', LB.LENS_C, 'diel', ('E', 'S', 'F'), 'F'),
    'O': ('sphere', C.FIX_SPHERE_C, 'opaque', ('E1', 'S1'), 'S1'),
}
ROOM_LEVELS = (1, 2, 4, 8)
ROIS = {
    'S': ('floor_caustic', 'floor_near', 'floor_far', 'walls', 'ceiling'),
    'LZ': ('focal', 'annulus', 'floor_rest', 'walls', 'ceiling'),
    'O': ('floor_near', 'floor_far', 'walls', 'ceiling'),
}
CONCENTRATED = {('S', 'floor_caustic'), ('LZ', 'focal'), ('LZ', 'annulus'), ('S', 'read_V0'), ('LZ', 'read_VTL')}
CONTROL = {('O', 'floor_near'), ('O', 'floor_far'), ('O', 'walls'), ('O', 'ceiling')}
READS = {'S': ('V0', 128), 'LZ': ('VTL', 128)}     # LZ: the VTL read follows the light (read_camera); for FIX_LIGHT it is WL119B's VTL


def read_camera(obj, light):
    """Through-object read camera. S: the fixed V0 (WL119A). LZ: WL119B's VTL placed relative to the light (offset (0.035, -0.30,
    0.035) from the light centre, aimed at the chief-ray foot, fov 40), so that through the lens it sees the light's focal region for
    every light (by reciprocity only a camera near the light sees the lens-lit floor through the lens); identical to VTL for FIX_LIGHT."""
    cams = cameras()
    if obj == 'S':
        return cams['V0']
    lp = np.asarray(light['pos'], float)
    k, _ = roi_centres(obj, light)
    return {'o': [float(lp[0] + 0.035), float(lp[1] - 0.30), float(lp[2] + 0.035)], 't': [float(k[0]), 0.0, float(k[2])], 'fov': 40.0}
RENDERS = {'S': ('VCS', 'VCC', 'V0'), 'LZ': ('VTL', 'VCL'), 'O': ('V0',)}
RENDER_RES = 256
NQ = 256                       # query points per ROI per light


def cameras():
    import common_b as CB
    return CB.CAMERAS


def body_of(name):
    shape, c, kind, _, _ = OBJECTS[name]
    return G.sphere_body(c, kind) if shape == 'sphere' else G.lens_body(c, kind)


def lights(split):
    if split == 'heldout':
        return C.c2_lights()[128:160]
    if split == 'dev':
        return C.c2_lights()[96:128]
    if split == 'fixture':
        return [C.FIX_LIGHT]
    if split == 'dict':
        return C.sample_lights(np.random.default_rng(1210601), 1536, C.FIX_SPHERE_C, L=None)
    raise KeyError(split)


def seed121(kind, key, idx):
    """seed = 1211000000 + base(kind) * 10^6 + (crc32(key) mod 997) * 1000 + idx."""
    base = {'ref': 11, 'src': 12, 'cons': 13, 'splat': 14, 'query': 15, 'dict': 16, 'test': 17, 'bench': 18, 'dense': 19}[kind]
    return 1211000000 + base * 10 ** 6 + (zlib.crc32(str(key).encode()) % 997) * 1000 + int(idx)


# ------------------------------------------------------------------------------------------------ ROIs and queries
def roi_centres(name, light):
    shape, c, kind, _, _ = OBJECTS[name]
    lp = np.asarray(light['pos'], float); c = np.asarray(c, float)
    k = c + (c - lp) * (c[1] / -(c - lp)[1])           # line from the light centre through the object centre, to y = 0
    return k, c


def roi_applies(name, roi, light):
    """Amendment 2: a floor disc ROI centred on the light-to-centre line's floor point (floor_caustic, focal, annulus) exists only for
    lights whose floor point lies inside the floor (|x|, |z| <= HALF); for the other lights that concentration falls on a wall and the
    ROI is not evaluated (the light is excluded from that estimand only). Every other ROI and every read exists for every light."""
    if roi in ('floor_caustic', 'focal', 'annulus'):
        k, _ = roi_centres(name, light)
        return abs(float(k[0])) <= G.HALF and abs(float(k[2])) <= G.HALF
    return True


def roi_test(name, roi, light, face, u, v):
    k, c = roi_centres(name, light)
    fl = face == 0
    x, z = u - G.HALF, v - G.HALF
    dk = torch.sqrt((x - k[0]) ** 2 + (z - k[2]) ** 2)
    dc = torch.sqrt((x - c[0]) ** 2 + (z - c[2]) ** 2)
    if roi == 'walls':
        return (face >= 1) & (face <= 3)
    if roi == 'ceiling':
        return face == 4
    if name in ('S', 'O'):
        cau = fl & (dk <= C.CAUSTIC_R)
        near = fl & (dc <= C.NEAR_R) & ~cau
        return {'floor_caustic': cau, 'floor_near': near, 'floor_far': fl & ~cau & ~near}[roi]
    foc = fl & (dk <= 0.10); ann = fl & (dk > 0.10) & (dk <= 0.30)
    return {'focal': foc, 'annulus': ann, 'floor_rest': fl & ~foc & ~ann}[roi]


def queries(name, roi, light, n, seed):
    """n uniform-area points of a ROI (rejection on its faces). Returns (face, u, v)."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    out_f, out_u, out_v = [], [], []
    got = 0
    faces = [0] if roi.startswith('floor') or roi in ('focal', 'annulus') else ([1, 2, 3] if roi == 'walls' else [4])
    k, _ = roi_centres(name, light)
    while got < n:
        m = 8 * n
        fi = torch.as_tensor(faces, device=DEV)[torch.randint(0, len(faces), (m,), generator=g, device=DEV)]
        su = torch.as_tensor([G.FACE_SIZE[f][0] for f in range(5)], dtype=DT, device=DEV)[fi]
        sv = torch.as_tensor([G.FACE_SIZE[f][1] for f in range(5)], dtype=DT, device=DEV)[fi]
        if roi in ('floor_caustic', 'focal', 'annulus'):
            r = C.CAUSTIC_R if roi == 'floor_caustic' else (0.10 if roi == 'focal' else 0.30)
            a = torch.rand((m, 2), generator=g, dtype=DT, device=DEV) * 2 - 1
            u = k[0] + G.HALF + r * a[:, 0]; v = k[2] + G.HALF + r * a[:, 1]
        else:
            a = torch.rand((m, 2), generator=g, dtype=DT, device=DEV)
            u, v = a[:, 0] * su, a[:, 1] * sv
        ok = roi_test(name, roi, light, fi, u, v) & (u >= 0) & (u < su) & (v >= 0) & (v < sv)
        out_f.append(fi[ok]); out_u.append(u[ok]); out_v.append(v[ok]); got += int(ok.sum())
        if got == 0 and len(out_f) > 20:
            raise RuntimeError(f'empty ROI {name} {roi}')
    return torch.cat(out_f)[:n], torch.cat(out_u)[:n], torch.cat(out_v)[:n]


# ------------------------------------------------------------------------------------------------ metric
def debiased(a_pairs, r_pairs):
    """Relative error of an arm against the reference with both noises removed.
    a_pairs = (aA, aB) independent arm realisations (or (a, a) for a deterministic arm), r_pairs = (rA, rB) reference halves; arrays
    of equal shape (pooled). Returns (eps, num, den, vr, va) with eps = sqrt(max(sum (a - r)^2 - vr - va, 0) / (sum r^2 - vr))."""
    aA, aB = a_pairs; rA, rB = r_pairs
    a = 0.5 * (aA + aB); r = 0.5 * (rA + rB)
    vr = float(((rA - rB) ** 2).sum() / 4); va = float(((aA - aB) ** 2).sum() / 4)
    num = float(((a - r) ** 2).sum()); den = float((r ** 2).sum())
    return math.sqrt(max(num - vr - va, 0.0) / max(den - vr, 1e-300)), num, den, vr, va


def stats_from_parts(parts):
    """parts: list over lights of (num, den, vr, va). Pooled debiased eps."""
    num = sum(p[0] for p in parts); den = sum(p[1] for p in parts); vr = sum(p[2] for p in parts); va = sum(p[3] for p in parts)
    return math.sqrt(max(num - vr - va, 0.0) / max(den - vr, 1e-300))


def bootstrap(parts, B=2000, seed=0, paired=None):
    """Cluster bootstrap over lights of the pooled eps (and of eps - eps_paired when paired parts are given). Returns (lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(parts)
    P = np.array(parts, np.float64)
    Q = np.array(paired, np.float64) if paired is not None else None
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        p = P[i].sum(0)
        e = math.sqrt(max(p[0] - p[2] - p[3], 0.0) / max(p[1] - p[2], 1e-300))
        if Q is not None:
            q = Q[i].sum(0)
            e -= math.sqrt(max(q[0] - q[2] - q[3], 0.0) / max(q[1] - q[2], 1e-300))
        vals.append(e)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
