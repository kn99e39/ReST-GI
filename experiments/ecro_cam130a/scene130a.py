"""WL130A scenes: textured back wall, several emitter spheres, tinted spheres; the process-local wrappers that make the unchanged
WL130 / WL128 / D01 modules see them.

Room variants (D01 room; only the back wall changes):
  plain  D01 per-face albedo (WL130 scenes)
  chk    back wall = black / white checker (tile TILE m, albedo 0.80 / 0.05 gray), aligned with the 3.125 cm cell lattice
  cchk   back wall = structured colour pattern on the same tile lattice (palette PALETTE)
Texture coordinates: back wall (face 1) u = x + HALF in [0, 3], v = y in [0, 2] (geom121.face_uv); tile (i, j) = (floor(u / TILE),
floor(v / TILE)). Mitsuba: a bitmap texture (nearest filter, clamp, raw linear values) on the D01 rectangle; its uv mapping is verified
against rho_at by tests130a (Mitsuba's own BSDF evaluation at ray hits).

Lights: a scene holds a list of emitter spheres (radius R_LIGHT, RGB radiance L, black BSDF). A light with L = 0 is present (occludes)
but does not emit. Every flight in the room is blocked by every sphere; light -> point segments are occluded by the other spheres.

Process-local wrappers (activate(scene)); the wrapped modules are imported unchanged:
  geom121.room_hit(o, d, light_c)   light_c is not None -> blocked by every scene sphere (single light: identical to the original)
  couple130.light_irradiance        + occlusion by the other spheres
  couple130.bounce_atoms            Lambert radiance at the hit uses rho_at (textured walls)
  scene128.atoms                    light -> boundary atoms occluded by the other spheres
  render128.first_hit / rho_of      emitter class for every sphere; rho_at (texture)
  tracer_d01.scene_dict             textured back wall; interior homogeneous absorbing medium for tinted spheres
"""
import math, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_mch130'))
import common130 as CM  # noqa: E402  (paths to ecro_opt128; torch memory cap)
import optics128 as O  # noqa: E402
import scene128 as S  # noqa: E402
import couple130 as CP  # noqa: E402
import render128 as R  # noqa: E402  (imports tracer_d01, Mitsuba)

TD = R.TD
mi, dr = R.mi, R.dr
G = S.G
C = S.C
DT, DEV = O.DT, O.DEV
HALF, ROOM_H = G.HALF, G.ROOM_H
R_LIGHT = S.R_LIGHT

TILE = 0.125                                   # 4 x 3.125 cm cells; 16 x 0.78125 cm bins
NTU, NTV = int(round(3.0 / TILE)), int(round(2.0 / TILE))
CHK_RHO = (0.80, 0.05)
PALETTE = np.array([[0.80, 0.80, 0.80], [0.75, 0.10, 0.08], [0.10, 0.60, 0.15], [0.10, 0.20, 0.75], [0.80, 0.65, 0.10],
                    [0.05, 0.05, 0.05]], np.float64)


def texture(room):
    """[NTV, NTU, 3] albedo of the back wall tiles (row j = v tile, column i = u tile) or None."""
    if room == 'plain':
        return None
    j, i = np.meshgrid(np.arange(NTV), np.arange(NTU), indexing='ij')
    if room == 'chk':
        a = np.where((i + j) % 2 == 0, CHK_RHO[0], CHK_RHO[1])
        return np.repeat(a[..., None], 3, -1).astype(np.float64)
    if room == 'cchk':
        return PALETTE[(i + 2 * j) % len(PALETTE)]
    raise KeyError(room)


# ------------------------------------------------------------------------------------------------ fixtures / lights
SIGMA_T1 = (0.4, 1.2, 3.0)          # tinted glass (WL128 PRISM_SIGMA), Beer absorption [1/m]
SIGMA_T2 = (2.5, 1.0, 0.3)          # E4 absorption edit (reversed tint)
P_FIX = tuple(C.FIX_LIGHT['pos'])
P_G = (-0.55, 1.60, -0.45)
P_B = (0.15, 1.70, 0.60)


def domain(fx):
    """fx: SPH (clear smooth), RSPH (clear rough), TSPH / TSPH2 (tinted smooth), RTSPH (tinted rough)."""
    alpha = O.RSPH_ALPHA if fx in ('RSPH', 'RTSPH') else 0.0
    sig = {'TSPH': SIGMA_T1, 'RTSPH': SIGMA_T1, 'TSPH2': SIGMA_T2}.get(fx, (0.0, 0.0, 0.0))
    return O.Domain(fx, [('ball', (0, 0, 0), O.R_SPH)], sigma_a=sig, alpha=alpha, faces=['sphere'])


def placement(fx, moved=False):
    if fx in ('SLAB', 'PRISM'):
        return S.placement(fx, 'moved' if moved else None)
    c = C.FIX_SPHERE_C_MOVED if moved else C.FIX_SPHERE_C
    return S.Placement(fx, domain(fx), O.Rigid(None, c))


def light(pos, L):
    return {'pos': [float(v) for v in pos], 'L': [float(v) for v in L]}


# ------------------------------------------------------------------------------------------------ active scene (process-local)
class Scene:
    def __init__(self, name, fx, room, lights, moved=False):
        self.name, self.fx, self.room, self.lights, self.moved = name, fx, room, lights, moved
        self.pl = placement(fx, moved)
        self.tex = texture(room)

    def ident(self):
        return {'name': self.name, 'fixture': self.fx, 'room': self.room, 'moved': self.moved, 'lights': self.lights,
                'placement': self.pl.ident(), 'texture_sha': S.sha_obj(self.tex.tolist()) if self.tex is not None else None}

    def emitting(self):
        return [k for k, l in enumerate(self.lights) if max(l['L']) > 0]

    def cfg(self):
        d = self.pl.dom
        if self.fx in ('SLAB', 'PRISM'):
            cfg = R.cfg_of(self.pl, self.lights[0])
            cfg['lights'] = self.lights
            return cfg
        obj = {'shape': 'sphere', 'kind': 'rough' if d.alpha > 0 else 'diel', 'c': self.pl.rigid.t.tolist()}
        if float(d.sigma_a.max()) > 0:
            obj['sigma_a'] = d.sigma_a.cpu().numpy().tolist()
        return {'object': obj, 'lights': self.lights}

    def integrator(self):
        return 'volpath' if float(self.pl.dom.sigma_a.max()) > 0 else 'path'


ACTIVE = {'scene': None}
_ORIG = {'room_hit': G.room_hit, 'light_irradiance': CP.light_irradiance, 'bounce_atoms': CP.bounce_atoms, 'atoms': S.atoms,
         'first_hit': R.first_hit, 'rho_of': R.rho_of, 'scene_dict': TD.scene_dict}


def centres():
    return [O.t3(l['pos']) for l in ACTIVE['scene'].lights]


def sphere_t(o, d, lc):
    """First positive hit distance of rays (o, d) on the emitter sphere at lc (inf if none)."""
    q = o - lc
    lo, hi = G._roots(torch.ones_like(o[:, 0]), O.dot(q, d), O.dot(q, q) - R_LIGHT ** 2)
    t = torch.where(lo > 1e-9, lo, torch.where(hi > 1e-9, hi, torch.full_like(lo, math.inf)))
    return torch.where(torch.isfinite(lo), t, torch.full_like(t, math.inf))


def room_hit_ml(o, d, light_c=None):
    face, u, v, t = _ORIG['room_hit'](o, d, None)
    if light_c is None:
        return face, u, v, t
    for lc in centres():
        ts = sphere_t(o, d, lc)
        face = torch.where(ts < t, torch.full_like(face, -1), face)
    p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
    u, v = G.face_uv(p, face)                    # as geom121.room_hit (u, v recomputed after blocking)
    return face, u, v, t


def _other_block(x, w, dist, k_self):
    """True where the segment x + s w, 0 < s < dist is blocked by an emitter sphere other than k_self."""
    b = torch.zeros_like(dist, dtype=torch.bool)
    for k, lc in enumerate(centres()):
        if k != k_self:
            b |= sphere_t(x, w, lc) < dist
    return b


def light_index(lt):
    for k, l in enumerate(ACTIVE['scene'].lights):
        if np.allclose(l['pos'], lt['pos']):
            return k
    raise KeyError('light not in the active scene')


def light_irradiance_ml(pl, lt, x, nrm, gen):
    lc = O.t3(lt['pos'])[None].expand_as(x)
    u = torch.rand((x.shape[0], 2), generator=gen, dtype=DT, device=DEV)
    w, Om = G.cone_sample(x, lc, u[:, 0], u[:, 1])
    cs = O.dot(nrm, w).clamp(min=0.0)
    ol = pl.rigid.to_local_p(x); dl = pl.rigid.to_local_d(w)
    hit, t, _ = pl.dom.enter(ol, dl)
    dist = torch.linalg.norm(lc - x, dim=-1)
    vis = ~(hit & (t < dist)) & ~_other_block(x, w, dist - R_LIGHT, light_index(lt))
    return (cs * Om * vis.to(DT))[:, None] * O.t3(lt['L'])[None, :]


def rho_at(face, u, v):
    """Lambert albedo [n, 3] at room points (face, u, v) of the active scene (texture on the back wall)."""
    rho = O.t3(S.FACE_RGB)[face.clamp(min=0)]
    tex = ACTIVE['scene'].tex if ACTIVE['scene'] is not None else None
    if tex is None:
        return rho
    T = O.t3(tex)
    i = torch.floor(u / TILE).long().clamp(0, NTU - 1); j = torch.floor(v / TILE).long().clamp(0, NTV - 1)
    m = face == 1
    return torch.where(m[:, None], T[j, i], rho)


def bounce_atoms_ml(pl, lt, n, gen, room=None):
    """couple130.bounce_atoms with rho_at at the hit (exact path) -- identical code otherwise."""
    Pb, f = pl.ports.sample_boundary(n, gen)
    nl = pl.dom.normal(Pb, f)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    wl = G.cosine_dir(nl, u[:, 0], u[:, 1])
    yw = pl.rigid.to_world_p(Pb); ww = pl.rigid.to_world_d(wl)
    face, uu, vv, t = G.room_hit(yw, ww, O.t3(lt['pos']))
    ok = face >= 0
    if room is not None:
        Lx = room.lookup(face, uu, vv)
    else:
        x = yw + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * ww
        nrm = CP.FACE_N[face.clamp(min=0)]
        Lx = rho_at(face, uu, vv) / math.pi * CP.light_irradiance(pl, lt, x, nrm, gen)
    flux = Lx * (math.pi * pl.ports.area / n)
    flux = torch.where(ok[:, None], flux, torch.zeros_like(flux))
    keep = flux.sum(1) > 0
    return Pb[keep], f[keep], -wl[keep], flux[keep]


def atoms_ml(pl, lt, n, gen):
    """scene128.atoms + occlusion of the boundary -> light segment by the other emitter spheres."""
    Pb, f = pl.ports.sample_boundary(n, gen)
    nl = pl.dom.normal(Pb, f)
    yw = pl.rigid.to_world_p(Pb); nw = pl.rigid.to_world_d(nl)
    lc = O.t3(lt['pos'])[None].expand(n, 3)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    w, Om = G.cone_sample(yw, lc, u[:, 0], u[:, 1])
    cs = O.dot(nw, w)
    dist = torch.linalg.norm(lc - yw, dim=-1)
    ok = (cs > 0) & ~_other_block(yw, w, dist - R_LIGHT, light_index(lt))
    flux = (cs * Om * pl.ports.area / n)[:, None] * O.t3(lt['L'])[None, :]
    d_in = -pl.rigid.to_local_d(w)
    return Pb[ok], f[ok], d_in[ok], flux[ok]


class RoomStateTex:
    """couple130.RoomState with the Lambert albedo evaluated per sample point (rho_at); on untextured faces equal to RoomState up to
    float summation order."""

    def __init__(self, pl, lt, m_per_cell, gen):
        L = torch.zeros((CP.K.NC3, 3), dtype=DT, device=DEV)
        off = 0
        s = int(round(math.sqrt(m_per_cell)))
        for fc, iu, iv, h in CP.coarse_cells():
            n = iu.size
            iu_t = torch.as_tensor(iu, device=DEV).repeat_interleave(s * s); iv_t = torch.as_tensor(iv, device=DEV).repeat_interleave(s * s)
            jj = torch.arange(s * s, device=DEV).repeat(n)
            ju = (jj % s).to(DT); jv = (jj // s).to(DT)
            r = torch.rand((n * s * s, 2), generator=gen, dtype=DT, device=DEV)
            u = (iu_t.to(DT) + (ju + r[:, 0]) / s) * h; v = (iv_t.to(DT) + (jv + r[:, 1]) / s) * h
            x = G.uv_to_world(fc, u, v)
            nrm = CP.FACE_N[fc].expand_as(x)
            E = CP.light_irradiance(pl, lt, x, nrm, gen)
            cell = off + torch.arange(n, device=DEV).repeat_interleave(s * s)
            fcv = torch.full_like(iu_t, fc)
            L.index_add_(0, cell, E * rho_at(fcv, u, v) / (math.pi * s * s))
            off += n
        self.L = L
        self.m_per_cell = s * s

    lookup = CP.RoomState.lookup


def first_hit_ml(pl, lt, o, d):
    """render128.first_hit with every emitter sphere (class 2); returns also the light index of class-2 hits (lidx, -1 otherwise)."""
    H = G.HALF
    out = o[:, 2] > H
    t0 = torch.where(out, (H - o[:, 2]) / torch.where(d[:, 2] < 0, d[:, 2], -torch.ones_like(d[:, 2])), torch.zeros_like(o[:, 2]))
    p0 = o + t0[:, None] * d
    through = ~out | ((d[:, 2] < 0) & (p0[:, 0].abs() <= H) & (p0[:, 1] >= 0) & (p0[:, 1] <= G.ROOM_H))
    f2, u2, v2, t = _ORIG['room_hit'](p0, d, None)
    tt = torch.where(through & (f2 >= 0), t + t0, torch.full_like(t, math.inf))
    ol = pl.rigid.to_local_p(o); dl = pl.rigid.to_local_d(d)
    hit, td, _ = pl.dom.enter(ol, dl)
    td = torch.where(hit, td, torch.full_like(td, math.inf))
    tl = torch.full_like(tt, math.inf); lidx = torch.full_like(f2, -1)
    for k, lc in enumerate(centres()):
        tk = sphere_t(o, d, lc)
        lidx = torch.where(tk < tl, torch.full_like(lidx, k), lidx)
        tl = torch.minimum(tl, tk)
    best = torch.minimum(torch.minimum(tt, tl), td)
    fin = torch.isfinite(best)
    cls = torch.full_like(f2, -1)
    cls = torch.where(fin & (best == tt), torch.ones_like(cls), cls)
    cls = torch.where(fin & (best == tl), torch.full_like(cls, 2), cls)
    cls = torch.where(fin & (best == td), torch.zeros_like(cls), cls)
    lidx = torch.where(cls == 2, lidx, torch.full_like(lidx, -1))
    p = o + torch.where(fin, best, torch.zeros_like(best))[:, None] * d
    return cls, f2, u2, v2, p, lidx


def _first_hit_compat(pl, lt, o, d):
    return first_hit_ml(pl, lt, o, d)[:5]


def _rho_of_compat(face):
    raise RuntimeError('render128.rho_of is face-only; WL130A readouts use rho_at(face, u, v)')


def scene_dict_ml(cfg, cam='V0', res=256, spp=64, seed=0, integrator='path'):
    d = _ORIG['scene_dict'](cfg, cam, res, spp, seed, integrator)
    sc = ACTIVE['scene']
    if sc is not None and sc.tex is not None:
        d['back']['bsdf'] = {'type': 'diffuse', 'reflectance': {'type': 'bitmap', 'bitmap': mi.Bitmap(sc.tex.astype(np.float32)),
                                                                 'filter_type': 'nearest', 'wrap_mode': 'clamp', 'raw': True}}
    o = cfg['object']
    if o.get('shape') == 'sphere' and 'sigma_a' in o:
        s = o['sigma_a']
        d['object']['interior'] = {'type': 'homogeneous', 'sigma_t': {'type': 'rgb', 'value': [x / max(s) for x in s]},
                                   'scale': max(s), 'albedo': 0.0}
    return d


def activate(scene):
    """Install the process-local wrappers for scene (idempotent; the originals stay available in _ORIG)."""
    ACTIVE['scene'] = scene
    G.room_hit = room_hit_ml
    CP.light_irradiance = light_irradiance_ml
    CP.bounce_atoms = bounce_atoms_ml
    S.atoms = atoms_ml
    R.first_hit = _first_hit_compat
    R.rho_of = _rho_of_compat
    TD.scene_dict = scene_dict_ml


def deactivate():
    ACTIVE['scene'] = None
    G.room_hit = _ORIG['room_hit']; CP.light_irradiance = _ORIG['light_irradiance']; CP.bounce_atoms = _ORIG['bounce_atoms']
    S.atoms = _ORIG['atoms']; R.first_hit = _ORIG['first_hit']; R.rho_of = _ORIG['rho_of']; TD.scene_dict = _ORIG['scene_dict']


# ------------------------------------------------------------------------------------------------ scene catalogue (WL130A)
WHITE = (60.0, 60.0, 60.0)


def catalogue():
    fix = lambda L=WHITE: light(P_FIX, L)
    W = [fix()]
    cat = {
        # Stage A (plain room, WL130 fixtures, WL128 references)
        'A_SPH': ('SPH', 'plain', W, False), 'A_RSPH': ('RSPH', 'plain', W, False),
        'A_SLAB': ('SLAB', 'plain', W, False), 'A_PRISM': ('PRISM', 'plain', W, False),
        # Stage B (checker background, visible emitter)
        'B_SPH': ('SPH', 'chk', W, False), 'B_RSPH': ('RSPH', 'chk', W, False),
        # Stage C (RGB)
        'C1_RGB': ('SPH', 'chk', [fix((60.0, 0.0, 0.0)), light(P_G, (0.0, 60.0, 0.0)), light(P_B, (0.0, 0.0, 60.0))], False),
        'C2_TSPH': ('TSPH', 'chk', W, False),
        'C3_CCHK': ('SPH', 'cchk', W, False),
        'C4_RTSPH': ('RTSPH', 'chk', W, False),
        # Stage E (frozen-weight edits; T0 = B_SPH / C2_TSPH)
        'E1_COL': ('SPH', 'chk', [fix((66.0, 36.0, 15.0))], False),
        'E2_MOV': ('SPH', 'chk', W, True),
        'E3_L1': ('SPH', 'chk', [fix((60.0, 48.0, 36.0)), light(P_G, (0.0, 0.0, 0.0))], False),
        'E3_L2': ('SPH', 'chk', [fix((0.0, 0.0, 0.0)), light(P_G, (30.0, 42.0, 60.0))], False),
        'E3_MIX': ('SPH', 'chk', [fix((30.0, 24.0, 18.0)), light(P_G, (30.0, 42.0, 60.0))], False),
        'E4_TSPH2': ('TSPH2', 'chk', W, False),
    }
    return {k: Scene(k, *v) for k, v in cat.items()}


E3_MIX = {'a': 0.5, 'b': 1.0}        # E3_MIX = a * E3_L1 + b * E3_L2 (light radiances)
