"""Spherical-emitter FIX and Lambert-room BOUNCE source state."""

import math

import numpy as np
import torch

from ..geometry.convex import cosine_dir, dot, normalize, onb
from ..geometry.optical_room import external_hit, face_normals, rho_at, sphere_t, uv_to_world
from ..transport.receivers import F3, FACE_NB, HB_R, NC3, bin_index, coarse_lut
from ..transport.state import BoundaryAtoms

DT = torch.float64
FACE_NORMALS = ((0, 1., 0), (0, 0, 1.), (1., 0, 0), (-1., 0, 0), (0, -1., 0))


def light_index(scene, light):
    for k, emitting in enumerate(scene.lights):
        if np.allclose(emitting['pos'], light['pos']):
            return k
    raise KeyError('light is outside the scene configuration')


def _other_block(scene, x, w, distance, emitter):
    blocked = torch.zeros_like(distance, dtype=torch.bool)
    for k, centre in enumerate(scene.centres):
        if k != emitter:
            blocked |= sphere_t(x, w, centre, scene.radius) < distance
    return blocked


def cone_sample(p, lc, u1, u2, radius):
    """Uniform direction in the cone that the light sphere (centre lc, radius supplied by the scene) subtends from points p. Returns (dir, Omega)."""
    w = lc - p
    dist = torch.linalg.norm(w, dim=-1)
    w = w / dist[:, None]
    sin_m = torch.clamp(radius / dist, max=1.0)
    cos_m = torch.sqrt(1 - sin_m ** 2)
    ct = 1 - u1 * (1 - cos_m)
    st = torch.sqrt(torch.clamp(1 - ct * ct, min=0.0))
    ph = 2 * math.pi * u2
    t, b = onb(w)
    d = normalize(t * (st * torch.cos(ph))[:, None] + b * (st * torch.sin(ph))[:, None] + w * ct[:, None])
    return d, 2 * math.pi * (1 - cos_m)


def light_irradiance(scene, lt, x, nrm, gen):
    lc = scene.tensor(lt['pos'])[None].expand_as(x)
    u = torch.rand((x.shape[0], 2), generator=gen, dtype=DT, device=scene.device)
    w, Om = cone_sample(x, lc, u[:, 0], u[:, 1], scene.radius)
    cs = dot(nrm, w).clamp(min=0.0)
    ol = scene.rigid.to_local_p(x); dl = scene.rigid.to_local_d(w)
    hit, t, _ = scene.dom.enter(ol, dl)
    dist = torch.linalg.norm(lc - x, dim=-1)
    vis = ~(hit & (t < dist)) & ~_other_block(scene, x, w, dist - scene.radius, light_index(scene, lt))
    return (cs * Om * vis.to(DT))[:, None] * scene.tensor(lt['L'])[None, :]


def bounce_incident(scene, lt, n, gen, room=None):
    """Gather Lambert room radiance into incident flux atoms at the optical boundary."""
    Pb, f = scene.ports.sample_boundary(n, gen)
    nl = scene.dom.normal(Pb, f)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=scene.device)
    wl = cosine_dir(nl, u[:, 0], u[:, 1])
    yw = scene.rigid.to_world_p(Pb); ww = scene.rigid.to_world_d(wl)
    face, uu, vv, t = external_hit(yw, ww, scene.centres, scene.radius)
    ok = face >= 0
    if room is not None:
        Lx = room.lookup(face, uu, vv)
    else:
        x = yw + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * ww
        nrm = face_normals(face)
        Lx = rho_at(scene, face, uu, vv) / math.pi * light_irradiance(scene, lt, x, nrm, gen)
    flux = Lx * (math.pi * scene.ports.area / n)
    flux = torch.where(ok[:, None], flux, torch.zeros_like(flux))
    keep = flux.sum(1) > 0
    return BoundaryAtoms(Pb[keep], f[keep], -wl[keep], flux[keep])


def emitter_incident(scene, lt, n, gen):
    """Gather direct spherical-emitter radiance into incident boundary atoms."""
    Pb, f = scene.ports.sample_boundary(n, gen)
    nl = scene.dom.normal(Pb, f)
    yw = scene.rigid.to_world_p(Pb); nw = scene.rigid.to_world_d(nl)
    lc = scene.tensor(lt['pos'])[None].expand(n, 3)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=scene.device)
    w, Om = cone_sample(yw, lc, u[:, 0], u[:, 1], scene.radius)
    cs = dot(nw, w)
    dist = torch.linalg.norm(lc - yw, dim=-1)
    ok = (cs > 0) & ~_other_block(scene, yw, w, dist - scene.radius, light_index(scene, lt))
    flux = (cs * Om * scene.ports.area / n)[:, None] * scene.tensor(lt['L'])[None, :]
    d_in = -scene.rigid.to_local_d(w)
    return BoundaryAtoms(Pb[ok], f[ok], d_in[ok], flux[ok])


def coarse_cells():
    """(face, u, v) centre and extent of every 3.125 cm receiver cell, in scene128.flat_pool order."""
    out = []
    h = HB_R * F3
    for fc in range(5):
        nu, nv = FACE_NB[fc][0] // F3, FACE_NB[fc][1] // F3
        iv, iu = np.meshgrid(np.arange(nv), np.arange(nu), indexing='ij')
        out.append((fc, iu.reshape(-1), iv.reshape(-1), h))
    return out


class RoomRadiance:
    """Coarse, camera-independent Lambert radiance for BOUNCE incidence."""

    def __init__(self, scene, lt, m_per_cell, gen):
        L = torch.zeros((NC3, 3), dtype=DT, device=scene.device)
        off = 0
        s = int(round(math.sqrt(m_per_cell)))
        for fc, iu, iv, h in coarse_cells():
            n = iu.size
            iu_t = torch.as_tensor(iu, device=scene.device).repeat_interleave(s * s); iv_t = torch.as_tensor(iv, device=scene.device).repeat_interleave(s * s)
            jj = torch.arange(s * s, device=scene.device).repeat(n)
            ju = (jj % s).to(DT); jv = (jj // s).to(DT)
            r = torch.rand((n * s * s, 2), generator=gen, dtype=DT, device=scene.device)
            u = (iu_t.to(DT) + (ju + r[:, 0]) / s) * h; v = (iv_t.to(DT) + (jv + r[:, 1]) / s) * h
            x = uv_to_world(fc, u, v)
            nrm = scene.tensor(FACE_NORMALS[fc]).expand_as(x)
            E = light_irradiance(scene, lt, x, nrm, gen)
            cell = off + torch.arange(n, device=scene.device).repeat_interleave(s * s)
            fcv = torch.full_like(iu_t, fc)
            L.index_add_(0, cell, E * rho_at(scene, fcv, u, v) / (math.pi * s * s))
            off += n
        self.L = L
        self.m_per_cell = s * s

        self.lut, _ = coarse_lut(scene.device)

    def lookup(self, face, u, v):
        idx = bin_index(face, u, v)
        out = torch.zeros((face.shape[0], 3), dtype=DT, device=face.device)
        ok = idx >= 0
        out[ok] = self.L[self.lut[idx[ok]]]
        return out
