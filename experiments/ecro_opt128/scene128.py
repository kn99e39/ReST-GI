"""WL128 scene layer: D01 room, sphere lights, optical-domain placements, light atoms (external source), exact external flight to
the room receivers, RGB receiver irradiance maps split by optical path family, multi-scale readouts and ROI metrics.

Scene = the D01 room (ecro_d01/common_d01, imported unchanged through geom121): open-front box x, z in [-1.5, 1.5], y in [0, 2],
Lambert faces floor 0.5 / back 0.6 / left red / right green / ceiling 0.7 (RGB, C.ALBEDO); spherical Lambertian emitter of radius
0.15 and uniform RGB radiance L (D01 FIX_LIGHT = (0.45, 1.65, -0.60), L = 60). One optical domain per scene, placed by a rigid
transform (object-local -> world).

External source (e_ext): incident radiance from the emitter on the exterior side of the domain boundary. Light atoms: boundary point
y area-uniform (pdf 1 / A), direction w uniform in the emitter cone (pdf 1 / Omega), flux = L cos(n, w) Omega A / N (zero if the
emitter is below the local tangent plane). The domain is convex, so the emitter is never occluded by the domain itself at a front-
facing boundary point, and the room never occludes the emitter.

Receivers: the five room faces, bins of HB_R = 0.78125 cm (= 3.125 cm / 4; every ECRO room level is an integer number of bins).
Receiver maps hold flux per bin [NBIN, 3]; irradiance = flux / HB_R^2; Lambert radiance = rho / pi * irradiance.
Path families (exact provenance from the oracle branch index): 0 'R' external reflection; 1 'TT' direct transmission (k = 0);
2 'TRT' one internal reflection (k = 1); 3 'TRkT' k >= 2 internal reflections; plus the overlapping tag 'TIR' (>= 1 total internal
reflection, smooth domains).
"""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch

import optics128 as O
import ports128 as P

G = O.G
C = G.C
DT, DEV = O.DT, O.DEV
HALF, ROOM_H = C.HALF, C.ROOM_H
R_LIGHT = C.R_LIGHT

HB_R = 0.03125 / 4
FACE_NB = tuple((int(round(su / HB_R)), int(round(sv / HB_R))) for su, sv in G.FACE_SIZE)
FACE_OFF = tuple(int(x) for x in np.cumsum([0] + [nu * nv for nu, nv in FACE_NB])[:-1])
NBIN = int(sum(nu * nv for nu, nv in FACE_NB))
FACE_MAT = (0, 1, 2, 3, 8)
FACE_RGB = np.array([C.ALBEDO[m] for m in FACE_MAT], np.float64)
FAMS = ('R', 'TT', 'TRT', 'TRkT')
NFAM = len(FAMS)
SCALES_CM = (0.78125, 1.5625, 3.125, 6.25, 12.5, 25.0)


def sha_obj(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ lights
def light(pos, L=60.0):
    return {'pos': [float(v) for v in pos], 'L': [float(L)] * 3 if np.isscalar(L) else [float(v) for v in L]}


FIX_LIGHT = light(C.FIX_LIGHT['pos'], C.FIX_LIGHT['L'])


def sample_lights(seed, n, avoid, min_d=0.45):
    """D01 light sampling rule (LIGHT_BOX, L_RANGE) with a WL128 seed; avoid = list of (centre, radius) keep-outs."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        p = np.array([rng.uniform(*C.LIGHT_BOX[a]) for a in 'xyz'])
        L = float(rng.uniform(*C.L_RANGE))
        if all(np.linalg.norm(p - np.asarray(c)) >= r + R_LIGHT + min_d for c, r in avoid):
            out.append(light(p, L))
    return out


# ------------------------------------------------------------------------------------------------ placements
def look_frame(u, d_out):
    """Rotation whose columns map object-local x -> -u, y -> -d_out, z -> u x d_out (prism: light enters leg_left along +x_local)."""
    u = np.asarray(u, float); u /= np.linalg.norm(u)
    d = np.asarray(d_out, float); d = d - u * (u @ d); d /= np.linalg.norm(d)
    R = np.stack([-u, -d, np.cross(u, d)], 1)
    assert abs(np.linalg.det(R) - 1) < 1e-12
    return R


def prism_rigid(centre, light_pos, tilt_deg=0.0, yaw_deg=0.0):
    """PRISM placement: cross-section plane vertical through the light direction; leg_left faces the light (entry near normal
    incidence, hypotenuse TIR), the TIR exit leaves leg_bottom downwards towards the light side. tilt rotates the prism about its
    axis (changes the hypotenuse incidence), yaw rotates the whole placement about +y (edit witness)."""
    c = np.asarray(centre, float); l = np.asarray(light_pos, float)
    u = l - c; u /= np.linalg.norm(u)
    h = np.array([u[0], 0, u[2]]); h /= np.linalg.norm(h)
    el = math.asin(u[1])
    d_out = math.sin(el) * h - math.cos(el) * np.array([0, 1.0, 0])     # perpendicular to u in the vertical plane, downwards
    R = look_frame(u, d_out)
    if tilt_deg:
        ax = R[:, 2]; a = math.radians(tilt_deg)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ R
    if yaw_deg:
        R = O.rot_y(math.radians(yaw_deg)) @ R
    return O.Rigid(R, c)


class Placement:
    """One optical domain in the room: domain (object-local, intrinsic), its ports, and the rigid transform (extrinsic)."""

    def __init__(self, name, dom, rigid):
        self.name, self.dom, self.rigid = name, dom, rigid
        self.ports = P.Ports(dom)

    def ident(self):
        return {'name': self.name, 'domain': self.dom.ident(), 'domain_hash': sha_obj(self.dom.ident()), 'rigid': self.rigid.ident()}

    def world_points(self, n=20000, seed=7):
        g = torch.Generator(device=DEV); g.manual_seed(seed)
        Pb, f = self.ports.sample_boundary(n, g)
        return self.rigid.to_world_p(Pb)


def placement(name, edit=None):
    """Primary placements (frozen in the protocol). edit: None or 'moved'."""
    if name in ('SPH', 'RSPH'):
        c = C.FIX_SPHERE_C_MOVED if edit == 'moved' else C.FIX_SPHERE_C
        return Placement(name, O.domain_by_name(name), O.Rigid(None, c))
    if name == 'SLAB':
        return Placement(name, O.slab_domain(), O.Rigid(O.rot_y(0.35), (0.0, 0.55, 0.0)))
    if name == 'PRISM':
        if edit == 'moved':
            return Placement(name, O.prism_domain(), prism_moved())
        return Placement(name, O.prism_domain(), prism_rigid(PRISM_C, FIX_LIGHT['pos'], PRISM_TILT))
    raise KeyError(name)


# PRISM placement constants (set in the pre-freeze placement exploration; see protocol128.json)
PRISM_C = (-0.30, 0.45, 0.20)
PRISM_TILT = 0.0
PRISM_EDIT_YAW = 25.0
PRISM_EDIT_T = (0.35, 0.0, -0.25)


def prism_moved():
    base = prism_rigid(PRISM_C, FIX_LIGHT['pos'], PRISM_TILT)
    R = O.rot_y(math.radians(PRISM_EDIT_YAW)) @ base.R
    return O.Rigid(R, np.asarray(PRISM_C) + np.asarray(PRISM_EDIT_T))


def domain_in_room(pl, margin=0.01):
    p = pl.world_points().cpu().numpy()
    return bool((p[:, 1] > margin).all() and (p[:, 1] < ROOM_H - margin).all() and (np.abs(p[:, 0]) < HALF - margin).all()
                and (np.abs(p[:, 2]) < HALF - margin).all())


# ------------------------------------------------------------------------------------------------ light atoms
def atoms(pl, lt, n, gen):
    """External source atoms on the domain boundary (object-local): (P, face, d_in, flux [n, 3]) for valid (front-facing) atoms.
    Returns also the world entry points (for diagnostics)."""
    Pb, f = pl.ports.sample_boundary(n, gen)
    nl = pl.dom.normal(Pb, f)
    yw = pl.rigid.to_world_p(Pb); nw = pl.rigid.to_world_d(nl)
    lc = O.t3(lt['pos'])[None, :].expand(n, 3)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    w, Om = G.cone_sample(yw, lc, u[:, 0], u[:, 1])
    cs = O.dot(nw, w)
    ok = cs > 0
    flux = (cs * Om * pl.ports.area / n)[:, None] * O.t3(lt['L'])[None, :]
    d_in = -pl.rigid.to_local_d(w)
    return Pb[ok], f[ok], d_in[ok], flux[ok]


def beam_atoms(pl, beam, n, gen):
    """BEAM source (scalar-ambiguity witness): a collimated disc beam of radius beam['r'] centred on the world ray (o, d) carrying
    total flux beam['phi'] (RGB); atoms are the beam's first entry points on the domain (missed beam rays carry no flux)."""
    o = np.asarray(beam['o'], float); d = np.asarray(beam['d'], float); d /= np.linalg.norm(d)
    t, b = np.linalg.svd(np.eye(3) - np.outer(d, d))[0][:, :2].T
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    r = beam['r'] * torch.sqrt(u[:, 0]); ph = 2 * math.pi * u[:, 1]
    org = O.t3(o)[None] + (r * torch.cos(ph))[:, None] * O.t3(t)[None] + (r * torch.sin(ph))[:, None] * O.t3(b)[None]
    dl = pl.rigid.to_local_d(O.t3(d)[None].expand(n, 3).contiguous())
    ol = pl.rigid.to_local_p(org)
    hit, tt, f = pl.dom.enter(ol, dl)
    Pb = ol + tt[:, None] * dl
    flux = O.t3(beam['phi'])[None, :].expand(n, 3) / n
    return Pb[hit], f[hit], dl[hit], flux[hit]


# ------------------------------------------------------------------------------------------------ receivers
def new_maps(nfam=NFAM + 1):
    """[nfam, NBIN, 3] flux maps (families + TIR tag)."""
    return torch.zeros((nfam, NBIN, 3), dtype=DT, device=DEV)


def bin_index(face, u, v):
    idx = torch.full_like(face, -1)
    for fc in range(5):
        nu, nv = FACE_NB[fc]
        m = face == fc
        iu = torch.floor(u / HB_R).long(); iv = torch.floor(v / HB_R).long()
        ok = m & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        idx = torch.where(ok, FACE_OFF[fc] + iv * nu + iu, idx)
    return idx


def fly(pl, lt, o_l, w_l, flux, maps, fam, tir=None):
    """Exact external flight of exit rays (object-local) to the room; deposits flux into maps[fam] (and maps[NFAM] where tir).
    Rays blocked by the emitter sphere or leaving through the open front are dropped. Returns deposited flux [3]."""
    o = pl.rigid.to_world_p(o_l); w = pl.rigid.to_world_d(w_l)
    face, u, v, _ = G.room_hit(o, w, O.t3(lt['pos']))
    idx = bin_index(face, u, v)
    m = idx >= 0
    if isinstance(fam, int):
        maps[fam].index_add_(0, idx[m], flux[m])
    else:
        for k in range(NFAM):
            mk = m & (fam == k)
            maps[k].index_add_(0, idx[mk], flux[mk])
    if tir is not None:
        mt = m & tir
        maps[NFAM].index_add_(0, idx[mt], flux[mt])
    return flux[m].sum(0)


def branch_family(b):
    """Oracle branch index b (0 = R, 1 + k = T R^k T) -> family id."""
    return 0 if b == 0 else (1 if b == 1 else (2 if b == 2 else 3))


# ------------------------------------------------------------------------------------------------ readouts / metrics
def face_view(m, fc):
    nu, nv = FACE_NB[fc]
    return m[..., FACE_OFF[fc]:FACE_OFF[fc] + nu * nv, :].reshape(*m.shape[:-2], nv, nu, m.shape[-1])


def pool(m, s):
    """Sum-pool a per-face flux map [..., NBIN, 3] by s x s bins -> list of per-face arrays [..., nv/s, nu/s, 3]."""
    out = []
    for fc in range(5):
        x = face_view(m, fc)
        nv, nu = x.shape[-3], x.shape[-2]
        x = x.reshape(*x.shape[:-3], nv // s, s, nu // s, s, x.shape[-1]).sum((-4, -2))
        out.append(x)
    return out


def flat_pool(m, s):
    return torch.cat([x.reshape(*x.shape[:-3], -1, x.shape[-1]) for x in pool(m, s)], -2)


def scale_factor(cm):
    return int(round(cm / (HB_R * 100)))


def rel_l1(a, b, mask=None):
    d = (a - b).abs(); r = b.abs()
    if mask is not None:
        d = d[mask]; r = r[mask]
    return float(d.sum() / r.sum().clamp(min=1e-30))


def centroid(m, fc):
    """Flux-weighted centroid (u, v) [m] and second moments of one face map [NBIN, 3] (channel-summed)."""
    x = face_view(m, fc).sum(-1)
    nv, nu = x.shape
    tot = x.sum()
    if float(tot) <= 0:
        return None
    uu = (torch.arange(nu, dtype=DT, device=x.device) + .5) * HB_R
    vv = (torch.arange(nv, dtype=DT, device=x.device) + .5) * HB_R
    cu = float((x.sum(0) * uu).sum() / tot); cv = float((x.sum(1) * vv).sum() / tot)
    su = math.sqrt(max(float((x.sum(0) * (uu - cu) ** 2).sum() / tot), 0)); sv = math.sqrt(max(float((x.sum(1) * (vv - cv) ** 2).sum() / tot), 0))
    return {'u': cu, 'v': cv, 'su': su, 'sv': sv, 'flux': float(tot)}


def radiance_rgb(m):
    """Lambert outgoing radiance per bin [.., NBIN, 3] from a flux map (rho / pi * E)."""
    rho = torch.cat([O.t3(FACE_RGB[fc])[None].expand(FACE_NB[fc][0] * FACE_NB[fc][1], 3) for fc in range(5)], 0)
    return m / (HB_R * HB_R) * rho / math.pi


# ------------------------------------------------------------------------------------------------ BEAM pair (scalar-ambiguity witness)
def beam_pair(pl, phi=1.0, radius=0.005, incl_deg=15.0):
    """Two collimated beams entering the SAME exterior port cell (patch, incident bin) of the domain at different positions
    (+- a quarter of the patch extent along the patch bitangent) with the same direction coordinates in the local port frame
    (identical object-local directions on a planar face): indistinguishable for the
    scalar (patch, bin) source state, distinct for a position-aware representation. Patch = the patch whose centre normal is most
    aligned with the FIX light direction. Returns ([beamA, beamB] in world coordinates, info)."""
    ports = pl.ports
    pid = torch.arange(ports.NP, device=DEV)
    q = torch.full((ports.NP, 4), 0.5, dtype=DT, device=DEV)
    Pc, fc, _ = ports.rays(pid, torch.zeros_like(pid), q, +1)
    t, b, n = ports.frame(Pc, fc, pid)
    lw = pl.rigid.to_local_p(O.t3(FIX_LIGHT['pos'])[None])[0]
    tow = O.normalize(lw[None] - Pc)
    best = int(torch.argmax(O.dot(n, tow)))
    P0, f0, t0, b0, n0 = Pc[best:best + 1], fc[best:best + 1], t[best:best + 1], b[best:best + 1], n[best:best + 1]
    fcx = ports.faces[int(f0)]
    ext = math.sqrt(ports.face_area[int(f0)] / fcx.npatch)
    a = math.radians(incl_deg)
    beams, cells = [], []
    for s in (-1, 1):
        Pq = P0 + s * 0.25 * ext * b0
        if fcx.kind == 'sphere':
            Pq = O.R_SPH * O.normalize(Pq)
        # same coordinates in the local port frame at each entry point (on a curved face the object-local directions differ)
        tq, bq, nq = ports.frame(Pq, f0, pl.ports.locate(Pq, f0)[0])
        w = O.normalize(math.cos(a) * nq + math.sin(a) * tq)          # outward direction towards the source
        pid_q, bn_q, qq, _ = ports.coords(Pq, f0, w, +1)
        cells.append((int(pid_q), int(bn_q)))
        ow = pl.rigid.to_world_p(Pq + 0.5 * w)[0].cpu().numpy(); dw = pl.rigid.to_world_d(-w)[0].cpu().numpy()
        beams.append({'o': ow.tolist(), 'd': dw.tolist(), 'r': radius, 'phi': [phi] * 3})
    return beams, {'cells': cells, 'same_cell': cells[0] == cells[1], 'patch': best, 'offset_m': 0.5 * ext}


# ------------------------------------------------------------------------------------------------ light sets (WL128 seeds)
LIGHT_AVOID = [((0.0, 0.45, 0.0), 0.30), ((0.0, 0.55, 0.0), 0.50), (PRISM_C, 0.30)]


def dev_lights():
    return sample_lights(1280001, 2, LIGHT_AVOID)


def held_lights():
    return sample_lights(1280101, 3, LIGHT_AVOID)
