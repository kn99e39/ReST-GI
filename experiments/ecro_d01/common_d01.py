"""D01 (independent dielectric research identifier, branch ecro_dielectric): workload, patch layout, materials, cameras, splits.

numpy only (no renderer import), so analysis / training scripts can import it without Mitsuba.

Workload W (meters, y up). An open-front room whose stationary Lambert surfaces carry material higher-order transport:
  floor       y = 0,     x, z in [-1.5, 1.5]      grey 0.5      12 x 12 patches (25 cm, the ECRO coarse density)
  back wall   z = -1.5,  x in [-1.5, 1.5], y in [0, 2]  grey 0.6   12 x 8
  left wall   x = -1.5,  z in [-1.5, 1.5], y in [0, 2]  red        12 x 8
  right wall  x = +1.5,  ...                            green      12 x 8
  ceiling     y = 2,     x, z in [-1.5, 1.5]      white 0.7     12 x 12 (closes the top so that higher-order transport is material)
Movable object (one per configuration):
  sphere  radius 0.30, centre (cx, cy, cz); 8 x 4 equal-area lat-long patches (scene86 density)
          kinds: diel (smooth dielectric, int_ior 1.5 / ext_ior 1.0), rough (roughdielectric GGX alpha 0.1), opaque (Lambert 0.5),
                 match (smooth dielectric ior 1.0 = index-matched null control)
  slab    horizontal glass plate 0.8 x 0.04 x 0.6 (smooth dielectric ior 1.5), centre (cx, cy, cz), yaw about y (Stage A / B only)
Light: one or more spherical area emitters, radius 0.15, uniform RGB radiance (area lights let camera path tracing reach the emitter
through delta chains; a point light cannot be reached through a delta chain by camera paths at all, XDT point-light checks).
"""
import hashlib, json, math, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PROTOCOL = HERE / 'protocol' / 'd01.json'

ROOM_H = 2.0
HALF = 1.5
R_SPH = 0.30
R_LIGHT = 0.15
NZ, NPHI = 4, 16                     # ECRO bins: 4 rings uniform in cos(theta) x 16 azimuth sectors, patch-local front hemisphere
NB = NZ * NPHI
KAPPA = 8                            # state rays per incident bin (ECRO86)
K = NB * KAPPA
PSRC = 16                            # source points per patch (ECRO86)
SPH_NPHI, SPH_NZ = 8, 4
SLAB_HALF = (0.40, 0.02, 0.30)
X, Y, Z = np.eye(3)

# material ids (stationary vocabulary + object materials)
MAT = {'floor': 0, 'back': 1, 'left': 2, 'right': 3, 'opaque': 4, 'diel': 5, 'rough': 6, 'match': 7, 'ceiling': 8}
ALBEDO = {0: (0.5, 0.5, 0.5), 1: (0.6, 0.6, 0.6), 2: (0.65, 0.25, 0.2), 3: (0.2, 0.55, 0.25), 4: (0.5, 0.5, 0.5), 8: (0.7, 0.7, 0.7)}
DIELECTRIC_MATS = (5, 6, 7)
NMAT = 9


def jd(x, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, indent=1, allow_nan=False), encoding='utf8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def rects():
    """Stationary rectangles: (name, centre, u, v, half_u, half_v, nu, nv, material); normal = u x v points into the room."""
    h, H = HALF, ROOM_H
    return [
        ('floor', np.array([0, 0, 0.0]), Z.copy(), X.copy(), h, h, 12, 12, 0),              # Z x X = +Y
        ('back', np.array([0, H / 2, -h]), X.copy(), Y.copy(), h, H / 2, 12, 8, 1),         # X x Y = +Z
        ('left', np.array([-h, H / 2, 0]), Y.copy(), Z.copy(), H / 2, h, 8, 12, 2),         # Y x Z = +X
        ('right', np.array([h, H / 2, 0]), Z.copy(), Y.copy(), h, H / 2, 12, 8, 3),         # Z x Y = -X
        ('ceiling', np.array([0, H, 0.0]), X.copy(), Z.copy(), h, h, 12, 12, 8),            # X x Z = -Y
    ]


def slab_rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])            # rotation about +y


SPR_LEV = 4      # SPR (dielectric-object surface refinement): the movable sphere's 8 x 4 patches become 32 x 16 equal-area patches


def sphere_grid(cfg):
    """(nphi, nz) of the movable sphere's equal-area lat-long patches: the ECRO 8 x 4, or 32 x 16 on the SPR layout. Geometry-only and
    object-attached (the patches move with the sphere); applied to the dielectric and the opaque control alike."""
    return (SPH_NPHI * SPR_LEV, SPH_NZ * SPR_LEV) if cfg.get('layout') == 'spr' else (SPH_NPHI, SPH_NZ)


class Layout:
    """Patch tables of one configuration. Patch ids: stationary rectangles in order (iu + nu * iv), then the sphere (iphi + nphi * iz)
    when the object is a sphere (nphi x nz from sphere_grid). Per stationary coarse cell: CBASE (its patch id) and CLEV (its level,
    1 in every D01 layout; the lookup in tracer_d01.locate reads both). The slab has no patches (Stage A / B only)."""

    def __init__(self, cfg):
        self.cfg = cfg
        R = rects()
        self.R = R
        base = 0; self.RBASE = []; self.CELLBASE = []; CB = []; CL = []
        P = []
        for ri, (name, c, u, v, hu, hv, nu, nv, m) in enumerate(R):
            self.RBASE.append(base); self.CELLBASE.append(len(CB))
            n = np.cross(u, v)
            for iv in range(nv):
                for iu in range(nu):
                    a0 = -hu + 2 * hu * iu / nu; b0 = -hv + 2 * hv * iv / nv
                    du, dv = 2 * hu / nu, 2 * hv / nv
                    lev = 1
                    CB.append(len(P)); CL.append(lev)
                    eu, ev = du / lev, dv / lev
                    for sv in range(lev):
                        for su in range(lev):
                            o = c + (a0 + su * eu) * u + (b0 + sv * ev) * v
                            P.append(dict(kind=0, rect=ri, o=o, e1=eu * u, e2=ev * v, c=o + (eu / 2) * u + (ev / 2) * v, n=n, t=u, b=v,
                                          area=eu * ev, mat=m, iphi=0, iz=0))
            base = len(P)
        self.NRECT = base
        self.CBASE = np.array(CB, np.int64); self.CLEV = np.array(CL, np.int64)
        self.has_sphere = cfg['object']['shape'] == 'sphere'
        self.SNPHI, self.SNZ = sphere_grid(cfg)
        if self.has_sphere:
            sc = np.array(cfg['object']['c'], np.float64)
            m = MAT[cfg['object']['kind']]
            snp, snz = sphere_grid(cfg)
            for iz in range(snz):
                for ip in range(snp):
                    zc = -1 + 2 * (iz + .5) / snz; ph = -math.pi + 2 * math.pi * (ip + .5) / snp; r = math.sqrt(1 - zc * zc)
                    n = np.array([r * math.cos(ph), zc, r * math.sin(ph)])      # lat-long about +y: z-coordinate of the scene86 code -> y
                    ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
                    P.append(dict(kind=1, rect=-1, o=sc, e1=np.zeros(3), e2=np.zeros(3), c=sc + R_SPH * n, n=n, t=t, b=np.cross(n, t),
                                  area=4 * math.pi * R_SPH ** 2 / (snz * snp), mat=m, iphi=ip, iz=iz))
            self.SC = sc
        else:
            self.SC = np.array([0, -10.0, 0])
        self.N = len(P)
        g = lambda k: np.array([p[k] for p in P])
        self.PK, self.PO, self.PE1, self.PE2, self.PC, self.PN, self.PT, self.PB = g('kind'), g('o'), g('e1'), g('e2'), g('c'), g('n'), g('t'), g('b')
        self.PAREA, self.PMAT, self.PIPHI, self.PIZ, self.PRECT = g('area'), g('mat'), g('iphi'), g('iz'), g('rect')
        self.diel_patch = np.isin(self.PMAT, DIELECTRIC_MATS)

    def ptb(self):
        """Flat per-patch table for the tracer: o(3) e1(3) e2(3) t(3) b(3) n(3) sph(1) iphi(1) iz(1) -> 21 floats per patch (pt86)."""
        T = np.concatenate([self.PO, self.PE1, self.PE2, self.PT, self.PB, self.PN, (self.PK == 1)[:, None].astype(float),
                            self.PIPHI[:, None].astype(float), self.PIZ[:, None].astype(float)], 1)
        return T.astype(np.float32)

    def rect_table(self):
        """Per rectangle: c(3) u(3) v(3) hu hv nu nv cellbase -> 14 floats (cellbase indexes CBASE / CLEV)."""
        out = []
        for ri, (name, c, u, v, hu, hv, nu, nv, m) in enumerate(self.R):
            out.append(np.concatenate([c, u, v, [hu, hv, nu, nv, self.CELLBASE[ri]]]))
        return np.array(out, np.float32)


def remap_table(T, L_src, L_dst):
    """Stale control: every stationary patch of L_dst takes the table of the L_src patch that contains its centre (old radiance attached to
    the stationary surfaces); sphere patches keep their own index (old radiance attached to the moved object). T [N_src, NB, 3] (sub 1).
    For the D01 layouts (static stationary grid, object-attached sphere patches) this is the identity; it is kept explicit."""
    T = np.asarray(T).reshape(L_src.N, NB, 3)
    out = np.zeros((L_dst.N, NB, 3), T.dtype)
    for j in range(L_dst.NRECT):
        ri = L_dst.PRECT[j]; name, c, u, v, hu, hv, nu, nv, m = L_src.R[ri]
        rel = L_dst.PC[j] - c
        a = (rel @ u / hu + 1) * 0.5 * nu; b = (rel @ v / hv + 1) * 0.5 * nv
        iu, iv = min(max(int(a), 0), nu - 1), min(max(int(b), 0), nv - 1)
        ci = L_src.CELLBASE[ri] + iu + nu * iv
        lev = L_src.CLEV[ci]
        ku, kv = min(max(int((a - iu) * lev), 0), lev - 1), min(max(int((b - iv) * lev), 0), lev - 1)
        out[j] = T[L_src.CBASE[ci] + ku + lev * kv]
    ns = L_dst.N - L_dst.NRECT
    if ns:
        assert L_src.N - L_src.NRECT == ns, 'sphere grids differ'
        out[L_dst.NRECT:] = T[L_src.NRECT:L_src.NRECT + ns]
    return out


def bin_dirs():
    """Unit centre direction of each bin in the patch frame [NB, 3] (pt86 convention: phi = atan2(y, x) + pi)."""
    out = []
    for b in range(NB):
        z = (b // NPHI + .5) / NZ; ph = (b % NPHI + .5) * 2 * math.pi / NPHI - math.pi; r = math.sqrt(1 - z * z)
        out.append([r * math.cos(ph), r * math.sin(ph), z])
    return np.array(out, np.float32)


# ------------------------------------------------------------------------------------------------ configurations
def sphere_cfg(kind, c):
    return {'shape': 'sphere', 'kind': kind, 'c': [float(v) for v in c]}


def slab_cfg(c, yaw=0.0):
    return {'shape': 'slab', 'kind': 'diel', 'c': [float(v) for v in c], 'yaw': float(yaw)}


def none_cfg():
    return {'shape': 'none', 'kind': 'none', 'c': [0.0, -10.0, 0.0]}


def light(pos, L=60.0):
    return {'pos': [float(v) for v in pos], 'L': [float(L)] * 3 if np.isscalar(L) else [float(v) for v in L]}


CAMERAS = {
    'V0': {'o': [0.0, 1.15, 3.3], 't': [0.0, 0.45, -0.2], 'fov': 46.0},
    'V1': {'o': [1.9, 1.5, 2.6], 't': [-0.2, 0.3, -0.3], 'fov': 46.0},
}

# Fixture set (fixed before any evidence; light position chosen in the pre-freeze design exploration explore_d01.py so that the
# refractive caustic is camera-visible from V0 and V1): one geometry, one light, every object kind. The sphere sits 0.15 m above the
# floor; the paraxial ball-lens focus lies 0.45 m from the centre, close to the floor along the light direction.
FIX_LIGHT = light([0.45, 1.65, -0.60])
FIX_SPHERE_C = [0.0, 0.45, 0.0]
FIX_SPHERE_C_MOVED = [-0.45, 0.45, 0.25]
FIXTURES = {
    'S': {'object': sphere_cfg('diel', FIX_SPHERE_C), 'lights': [FIX_LIGHT]},
    'R': {'object': sphere_cfg('rough', FIX_SPHERE_C), 'lights': [FIX_LIGHT]},
    'O': {'object': sphere_cfg('opaque', FIX_SPHERE_C), 'lights': [FIX_LIGHT]},
    'M': {'object': sphere_cfg('match', FIX_SPHERE_C), 'lights': [FIX_LIGHT]},
    'N': {'object': none_cfg(), 'lights': [FIX_LIGHT]},
    'L': {'object': slab_cfg([0.0, 0.55, 0.0], 0.35), 'lights': [FIX_LIGHT]},
    'S_moved': {'object': sphere_cfg('diel', FIX_SPHERE_C_MOVED), 'lights': [FIX_LIGHT]},
    'O_moved': {'object': sphere_cfg('opaque', FIX_SPHERE_C_MOVED), 'lights': [FIX_LIGHT]},
}
# ROI masks of a fixture come from this fixture's primary-ray class map (same sphere position -> identical ROIs across S/R/O/M/N)
ROI_SOURCE = {'S': 'S', 'R': 'S', 'O': 'S', 'M': 'S', 'N': 'S', 'L': 'L', 'S_moved': 'S_moved', 'O_moved': 'S_moved'}
EMIT_DILATE = 4          # pixels around the camera-visible emitter excluded from every ROI
CAUSTIC_R = 0.15         # m, floor ROI radius around the paraxial caustic centre
NEAR_R = 0.60            # m, floor ROI radius around the object's vertical projection


def caustic_centre(obj_c, light_pos):
    """Paraxial caustic centre on the floor: the line from the light centre through the sphere centre, continued to y = 0."""
    c = np.asarray(obj_c, float); l = np.asarray(light_pos, float); d = c - l
    return c + d * (c[1] / -d[1])


def rois(cls, P, cfg):
    """Boolean ROI masks [res, res] from a primary-ray class map (0 object, 1 floor, 2 back, 3 left, 4 right, 5 ceiling, 6 light,
    -1 miss) and hit points P [res, res, 3]."""
    em = cls == 6
    for _ in range(EMIT_DILATE):
        e2 = em.copy(); e2[1:] |= em[:-1]; e2[:-1] |= em[1:]; e2[:, 1:] |= em[:, :-1]; e2[:, :-1] |= em[:, 1:]; em = e2
    ok = ~em
    o = cfg['object']; c = np.asarray(o['c'], float)
    floor = (cls == 1) & ok
    dxz = np.hypot(P[..., 0] - c[0], P[..., 2] - c[2])
    R = {'object': (cls == 0) & ok}
    if o['shape'] == 'sphere':
        k = caustic_centre(c, cfg['lights'][0]['pos'])
        R['floor_caustic'] = floor & (np.hypot(P[..., 0] - k[0], P[..., 2] - k[2]) <= CAUSTIC_R)
    else:
        R['floor_caustic'] = np.zeros_like(floor)
    R['floor_near'] = floor & (dxz <= NEAR_R) & ~R['floor_caustic']
    R['floor_far'] = floor & ~R['floor_near'] & ~R['floor_caustic']
    R['walls'] = np.isin(cls, (2, 3, 4)) & ok
    R['ceiling'] = (cls == 5) & ok
    R['receiver'] = floor | R['walls'] | R['ceiling']
    return R


# ------------------------------------------------------------------------------------------------ learned-stage sampling rules
SPHERE_BOX = {'x': (-0.85, 0.85), 'y': (0.33, 0.60), 'z': (-0.85, 0.85)}
LIGHT_BOX = {'x': (-1.0, 1.0), 'y': (1.45, 1.75), 'z': (-0.9, 0.9)}
L_RANGE = (45.0, 75.0)
SEED = {'C2_lights': 1190301, 'D_train': 1190401, 'D_heldout_geom': 1190402, 'D_heldout_light': 1190403, 'E_lights': 1190501}


def sample_lights(rng, n, obj_c, L=None):
    lights = []
    while len(lights) < n:
        p = np.array([rng.uniform(*LIGHT_BOX[a]) for a in 'xyz'])
        if np.linalg.norm(p - np.asarray(obj_c)) < R_SPH + R_LIGHT + 0.5:
            continue
        lights.append(light(p, float(rng.uniform(*L_RANGE)) if L is None else L))
    return lights


def sample_config(seed_family, index, kind=None, n_lights=4):
    """Sphere configuration + n_lights lights from the D01 sampling rule. kind None: diel with probability 0.75, else opaque."""
    rng = np.random.default_rng([seed_family, index])
    if kind is None:
        kind = 'diel' if rng.random() < 0.75 else 'opaque'
    c = [rng.uniform(*SPHERE_BOX[a]) for a in 'xyz']
    return {'object': sphere_cfg(kind, c), 'lights': sample_lights(rng, n_lights, c)}


def c2_lights(n=160):
    """Stage C2 light set at the fixture geometry (radiance 60): the first 128 train, the last 32 held out."""
    return sample_lights(np.random.default_rng(SEED['C2_lights']), n, FIX_SPHERE_C, L=60.0)


def e_sequence(n=8):
    """Stage E dynamic sequence: a smooth-glass sphere translated along a line through the training box; two held-out lights."""
    a = np.array([-0.60, 0.42, -0.35]); b = np.array([0.60, 0.48, 0.45])
    rng = np.random.default_rng(SEED['E_lights'])
    cs = [a + (b - a) * k / (n - 1) for k in range(n)]
    lights = []
    while len(lights) < 2:
        cand = sample_lights(rng, 1, cs[0])[0]
        if all(np.linalg.norm(np.asarray(cand['pos']) - c) >= R_SPH + R_LIGHT + 0.5 for c in cs):
            lights.append(cand)
    return [{'object': sphere_cfg('diel', c), 'lights': lights} for c in cs]


def mat_row(m):
    """69-dim material descriptor of the learned stage (D01-local vocabulary; same width as the ECRO86 rows):
    [0:3] Lambert albedo, [3] Lambert, [4] smooth dielectric, [5] rough dielectric, [6] relative ior - 1, [7] GGX alpha."""
    r = np.zeros(69, np.float32)
    if m in ALBEDO:
        r[0:3] = ALBEDO[m]; r[3] = 1
    elif m == MAT['diel']:
        r[4] = 1; r[6] = 0.5
    elif m == MAT['rough']:
        r[5] = 1; r[6] = 0.5; r[7] = 0.1
    elif m == MAT['match']:
        r[4] = 1
    return r
