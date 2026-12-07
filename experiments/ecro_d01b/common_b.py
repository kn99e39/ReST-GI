"""WL119B (D01B) workload additions on top of the unchanged WL119A definitions (common_d01): new fixtures (IOR / roughness
continuity spheres, the biconvex lens and its controls), zoom / through-lens cameras, lens ROIs, the extended material vocabulary and a
layout that also carries lens patches and finer sphere grids. numpy only.

Everything WL119A defines (room, patch grid, bins, the fixture light, FIXTURES, CAMERAS V0 / V1, ROIs of the sphere fixtures,
c2_lights, sample rules, the D01 material rows) is imported, not copied: WL119A data are read with WL119A semantics.
"""
import json, math
from pathlib import Path
import numpy as np

import common_d01 as C
import lens_b as LB

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'protocol' / 'd01b.json'

# ------------------------------------------------------------------------------------------------ materials
# WL119A ids 0-8 are unchanged; 9 = smooth dielectric IOR 1.05 (weak interface), 10 = rough GGX alpha 0.01
MAT = dict(C.MAT); MAT.update({'diel105': 9, 'rough001': 10})
NMAT = 11
IOR = {'diel': 1.5, 'match': 1.0, 'diel105': 1.05, 'rough': 1.5, 'rough001': 1.5}
ALPHA = {'rough': 0.1, 'rough001': 0.01}
SMOOTH_DIEL = ('diel', 'match', 'diel105')
ROUGH_DIEL = ('rough', 'rough001')
DIEL_KINDS = SMOOTH_DIEL + ROUGH_DIEL
NULL_KINDS = ('match',)                      # index-matched (relative IOR 1) smooth dielectric = physically no optical interface
DIELECTRIC_MATS = tuple(MAT[k] for k in DIEL_KINDS)
ALBEDO = C.ALBEDO


def material(kind):
    """Mitsuba BSDF dict of an object kind (WL119A kinds keep their exact WL119A dicts)."""
    if kind in SMOOTH_DIEL:
        return {'type': 'dielectric', 'int_ior': IOR[kind], 'ext_ior': 1.0}
    if kind in ROUGH_DIEL:
        return {'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': ALPHA[kind], 'int_ior': IOR[kind], 'ext_ior': 1.0}
    if kind == 'opaque':
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': list(C.ALBEDO[4])}}
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ configurations
def lens_cfg(kind, c):
    return {'shape': 'lens', 'kind': kind, 'c': [float(v) for v in c]}


FIX = dict(C.FIXTURES)
FIX.update({
    'S105': {'object': C.sphere_cfg('diel105', C.FIX_SPHERE_C), 'lights': [C.FIX_LIGHT]},
    'R001': {'object': C.sphere_cfg('rough001', C.FIX_SPHERE_C), 'lights': [C.FIX_LIGHT]},
    'LZ': {'object': lens_cfg('diel', LB.LENS_C), 'lights': [C.FIX_LIGHT]},
    'LZ_O': {'object': lens_cfg('opaque', LB.LENS_C), 'lights': [C.FIX_LIGHT]},
    'LZ_M': {'object': lens_cfg('match', LB.LENS_C), 'lights': [C.FIX_LIGHT]},
    'LZ_moved': {'object': lens_cfg('diel', LB.LENS_C_MOVED), 'lights': [C.FIX_LIGHT]},
    # LZ_P: the glass lens in an opaque black annular plate (lens_b.plate_mesh): the floor under the lens is lit only through the lens
    'LZ_P': {'object': lens_cfg('diel', LB.LENS_C), 'lights': [C.FIX_LIGHT], 'plate': True},
})
# ROI masks come from this fixture's primary-ray class map (same object pose -> same ROIs); WL119A entries unchanged
ROI_SOURCE = dict(C.ROI_SOURCE)
ROI_SOURCE.update({'S105': 'S', 'R001': 'S', 'LZ': 'LZ', 'LZ_O': 'LZ', 'LZ_M': 'LZ', 'LZ_moved': 'LZ_moved', 'LZ_P': 'LZ'})

# cameras: WL119A V0 / V1 unchanged; VCS zooms on the sphere's floor caustic, VCL on the lens focal spot, VTL looks down through the lens
# at its focal spot (the controlled re-entry family camera -> lens -> floor -> lens -> light). Positions checked in the design
# exploration: VCS keeps >= 0.15 m clearance from the sphere for every ray to the caustic disc; VCL rays to the focal disc pass >= 0.69 m
# from the lens axis at lens height. VTL (revised in development, before any evidence): the first position (0.58, 1.30, -0.45) was
# chosen with straight lines and, through the refracting lens, sees the shadow annulus (numpy refraction trace: 0 of 10,802 lens pixels
# land in the focal disc, median 0.23 m from its centre). By reciprocity a camera sees the lens-lit floor through the lens only from
# inside the cone that joins the aperture to the light's conjugate region, i.e. close to the axis between the lens and the light. The
# revised VTL sits 0.05 m off the axis, 0.65 m above the lens centre and 0.15 m below the light sphere: every lens pixel's refracted
# pixel-centre chain lands in the focal disc (numpy trace, 9,280 / 9,280 at 128 px, median 0.057 m; moved lens 7,624 / 7,624).
SPH_CAUSTIC = C.caustic_centre(C.FIX_SPHERE_C, C.FIX_LIGHT['pos'])
CAMERAS = dict(C.CAMERAS)
CAMERAS.update({
    'VCS': {'o': [-0.85, 0.55, 1.35], 't': [float(SPH_CAUSTIC[0]), 0.0, float(SPH_CAUSTIC[2])], 'fov': 24.0},
    'VCL': {'o': [1.25, 0.95, 0.45], 't': [LB.LENS_C[0], 0.0, LB.LENS_C[2]], 'fov': 22.0},
    'VTL': {'o': [0.485, 1.35, -0.565], 't': [LB.LENS_C[0], 0.0, LB.LENS_C[2]], 'fov': 40.0},
    # VCC: ceiling zoom above the sphere (WL119A's ceiling class-2 failure: 0.128 with +12-15 % energy at V0 on 51 blocks)
    'VCC': {'o': [0.2, 0.9, 1.0], 't': [0.0, 2.0, -0.3], 'fov': 50.0},
})

def zoom_camera(obj_c, light_pos, r_obj, disc=0.15, fov=24.0):
    """Per-light caustic zoom ('ZC'; geometry only, fixed before evidence): aimed at the paraxial caustic centre k of the light through
    the object; origin searched over 24 azimuths x elevations {0.30, 0.40, 0.50, 0.60} m at 1.4 m horizontal distance from k, inside
    the room (|x|, |z| <= 1.4), maximising the clearance between the object sphere (radius r_obj) and every ray to the caustic disc
    (radius `disc`); ties -> lower elevation, then smaller azimuth index. Returns the camera dict and its clearance (m)."""
    k = C.caustic_centre(obj_c, light_pos); c = np.asarray(obj_c, float)
    best = None
    for ie, el in enumerate((0.30, 0.40, 0.50, 0.60)):
        for ia in range(24):
            a = 2 * math.pi * ia / 24
            o = k + np.array([1.4 * math.cos(a), el, 1.4 * math.sin(a)])
            if abs(o[0]) > 1.4 or abs(o[2]) > 1.4:
                continue
            worst = 9.0
            for b in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                for rr in (0.0, disc / 2, disc):
                    t = k + np.array([rr * math.cos(b), 0.0, rr * math.sin(b)]); d = t - o
                    sp = np.clip(np.dot(c - o, d) / np.dot(d, d), 0, 1)
                    worst = min(worst, float(np.linalg.norm(o + sp * d - c) - r_obj))
            key = (round(worst, 6), -ie, -ia)
            if best is None or key > best[0]:
                best = (key, o, worst)
    return {'o': [float(x) for x in best[1]], 't': [float(k[0]), 0.0, float(k[2])], 'fov': fov}, best[2]


FOCAL_R = 0.10          # m, floor ROI radius around the lens chief-ray foot (light centre through lens centre to y = 0)
ANNULUS_R = 0.30        # m, outer radius of the lens shadow-annulus ROI


def object_caustic_centre(cfg):
    o = cfg['object']
    return C.caustic_centre(o['c'], cfg['lights'][0]['pos'])


def rois(cls, P, cfg, through=None):
    """WL119A ROIs for spheres / slab / none (common_d01.rois unchanged); for the lens: object, focal, annulus, floor_near, floor_far,
    walls, ceiling, receiver (floor ROIs disjoint) and, with `through` (tracer_b.Ctx.through_floor), the through-lens images of the
    focal disc and of the annulus (through_focal, through_annulus: lens pixels whose refracted pixel-centre chain lands there)."""
    o = cfg['object']
    if o['shape'] != 'lens':
        return C.rois(cls, P, cfg)
    em = cls == 6
    for _ in range(C.EMIT_DILATE):
        e2 = em.copy(); e2[1:] |= em[:-1]; e2[:-1] |= em[1:]; e2[:, 1:] |= em[:, :-1]; e2[:, :-1] |= em[:, 1:]; em = e2
    ok = ~em
    c = np.asarray(o['c'], float)
    k = object_caustic_centre(cfg)
    floor = (cls == 1) & ok
    dk = np.hypot(P[..., 0] - k[0], P[..., 2] - k[2]); dc = np.hypot(P[..., 0] - c[0], P[..., 2] - c[2])
    R = {'object': (cls == 0) & ok}
    R['focal'] = floor & (dk <= FOCAL_R)
    R['annulus'] = floor & (dk > FOCAL_R) & (dk <= ANNULUS_R)
    R['floor_near'] = floor & (dc <= C.NEAR_R) & ~R['focal'] & ~R['annulus']
    R['floor_far'] = floor & ~R['floor_near'] & ~R['focal'] & ~R['annulus']
    R['walls'] = np.isin(cls, (2, 3, 4)) & ok
    R['ceiling'] = (cls == 5) & ok
    R['receiver'] = floor | R['walls'] | R['ceiling']
    if through is not None:
        dt = np.hypot(through[..., 0] - k[0], through[..., 2] - k[2])
        tl = R['object'] & np.isfinite(dt)
        R['through_focal'] = tl & (dt <= FOCAL_R)
        R['through_annulus'] = tl & (dt > FOCAL_R) & (dt <= ANNULUS_R)
    return R


# ------------------------------------------------------------------------------------------------ layouts
SPH_LEVELS = {'coarse': 1, 'h2': 2, 'spr': 4, 'f8': 8}       # sphere lat-long grid = (8 l) x (4 l); spr = WL119A SPR (32 x 16)
LENS_LEVELS = {'coarse': 1, 'h2': 2, 'spr': 4, 'f8': 8}


def object_level(cfg):
    return (SPH_LEVELS if cfg['object']['shape'] == 'sphere' else LENS_LEVELS).get(cfg.get('layout', 'coarse'), 1)


class Layout(C.Layout):
    """WL119A Layout (stationary rectangles + sphere patches, identical ids / frames / areas for the coarse and 'spr' layouts) extended
    with: sphere grids at any level ('h2', 'f8'), and lens patches (kind 2) after the rectangles. Per-patch fields for the tracer table:
    kind (0 rect, 1 sphere, 2 lens), i1 / i2 (sphere iphi / iz; lens ring-or-band / sector), surf (lens face 0 top, 1 bottom, 2 rim)."""

    def __init__(self, cfg):
        o = cfg['object']
        lev = object_level(cfg)
        if o['shape'] == 'sphere' and (cfg.get('layout', 'coarse') not in ('coarse', 'spr') or o['kind'] not in C.MAT):
            # finer sphere grids or WL119B-only materials: build the WL119A layout (coarse grid, a WL119A material), then replace the sphere
            # patches with the same formulas at the requested level and material id
            base = dict(cfg); base['layout'] = 'coarse'; base['object'] = dict(o, kind='diel')
            super().__init__(base)
            self.cfg = cfg
            self._rebuild_sphere(lev)
        elif o['shape'] == 'lens':
            base = dict(cfg); base['object'] = dict(o, shape='none')
            super().__init__(base)
            self.cfg = cfg
            self._add_lens(lev)
        else:
            super().__init__(cfg)
        self.level = lev
        self.SURF = np.asarray(self._surf) if hasattr(self, '_surf') else np.full(self.N, -1)
        self.has_lens = o['shape'] == 'lens'

    def _arrays_from(self, P):
        g = lambda k: np.array([p[k] for p in P])
        self.N = len(P)
        self.PK, self.PO, self.PE1, self.PE2, self.PC, self.PN, self.PT, self.PB = g('kind'), g('o'), g('e1'), g('e2'), g('c'), g('n'), g('t'), g('b')
        self.PAREA, self.PMAT, self.PIPHI, self.PIZ, self.PRECT = g('area'), g('mat'), g('iphi'), g('iz'), g('rect')
        self.diel_patch = np.isin(self.PMAT, DIELECTRIC_MATS)

    def _rect_list(self):
        return [dict(kind=int(self.PK[i]), rect=int(self.PRECT[i]), o=self.PO[i], e1=self.PE1[i], e2=self.PE2[i], c=self.PC[i], n=self.PN[i],
                     t=self.PT[i], b=self.PB[i], area=float(self.PAREA[i]), mat=int(self.PMAT[i]), iphi=0, iz=0) for i in range(self.NRECT)]

    def _rebuild_sphere(self, lev):
        P = self._rect_list()
        sc = np.array(self.cfg['object']['c'], np.float64); m = MAT[self.cfg['object']['kind']]
        snp, snz = C.SPH_NPHI * lev, C.SPH_NZ * lev
        for iz in range(snz):
            for ip in range(snp):
                zc = -1 + 2 * (iz + .5) / snz; ph = -math.pi + 2 * math.pi * (ip + .5) / snp; r = math.sqrt(1 - zc * zc)
                n = np.array([r * math.cos(ph), zc, r * math.sin(ph)])
                ax = np.eye(3)[np.argmin(np.abs(n))]; t = ax - n * (ax @ n); t /= np.linalg.norm(t)
                P.append(dict(kind=1, rect=-1, o=sc, e1=np.zeros(3), e2=np.zeros(3), c=sc + C.R_SPH * n, n=n, t=t, b=np.cross(n, t),
                              area=4 * math.pi * C.R_SPH ** 2 / (snz * snp), mat=m, iphi=ip, iz=iz))
        self.SNPHI, self.SNZ = snp, snz
        self.has_sphere = True; self.SC = sc
        self._arrays_from(P)

    def _add_lens(self, lev):
        P = self._rect_list()
        lc = np.array(self.cfg['object']['c'], np.float64); m = MAT[self.cfg['object']['kind']]
        surf = [-1] * len(P)
        for q in LB.patches(lc, lev):
            P.append(dict(kind=2, rect=-1, o=lc, e1=np.zeros(3), e2=np.zeros(3), c=q['c'], n=q['n'], t=q['t'], b=q['b'], area=q['area'],
                          mat=m, iphi=q['i1'], iz=q['i2']))
            surf.append(q['surf'])
        self.has_sphere = False; self.has_lens = True; self.LC = lc
        self.SC = np.array([0, -10.0, 0])
        self._surf = np.array(surf)
        self._arrays_from(P)

    def ptb(self):
        """Flat per-patch table for tracer_b: o(3) e1(3) e2(3) t(3) b(3) n(3) kind(1) i1(1) i2(1) surf(1) -> 22 floats per patch."""
        surf = self.SURF if hasattr(self, 'SURF') else np.full(self.N, -1)
        T = np.concatenate([self.PO, self.PE1, self.PE2, self.PT, self.PB, self.PN, self.PK[:, None].astype(float),
                            self.PIPHI[:, None].astype(float), self.PIZ[:, None].astype(float), np.asarray(surf, float)[:, None]], 1)
        return T.astype(np.float32)


def config_digest(cfg):
    return C.digest(cfg)


def jd(x, path):
    C.jd(x, path)
