"""Geometry of the open-front optical room."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from .convex import _roots, dot

DT = torch.float64
HALF, ROOM_H = 1.5, 2.0
FACE_SIZE = ((3.0, 3.0), (3.0, 2.0), (3.0, 2.0), (3.0, 2.0), (3.0, 3.0))


def face_uv(p, face):
    x, y, z = p[:, 0] + HALF, p[:, 1], p[:, 2] + HALF
    u = torch.where((face == 0) | (face == 4) | (face == 1), x, z)
    v = torch.where((face == 0) | (face == 4), z, y)
    return u, v


def uv_to_world(face, u, v):
    """Inverse of face_uv (numpy or torch, scalar face)."""
    lib = torch if torch.is_tensor(u) else np
    if face == 0:
        return lib.stack([u - HALF, 0 * u, v - HALF], -1)
    if face == 4:
        return lib.stack([u - HALF, 0 * u + ROOM_H, v - HALF], -1)
    if face == 1:
        return lib.stack([u - HALF, v, 0 * u - HALF], -1)
    if face == 2:
        return lib.stack([0 * u - HALF, v, u - HALF], -1)
    return lib.stack([0 * u + HALF, v, u - HALF], -1)


def room_hit(o, d):
    """First room face hit of rays starting inside the room. Returns (face [-1 lost / blocked], u, v, t)."""
    n = o.shape[0]
    big = torch.full((n,), math.inf, dtype=DT, device=o.device)
    cand = []
    # floor y=0, ceiling y=2, back z=-1.5, left x=-1.5, right x=+1.5, front z=+1.5 (open)
    def plane(axis, val):
        dd = d[:, axis]
        t = (val - o[:, axis]) / torch.where(dd != 0, dd, torch.ones_like(dd))
        return torch.where((dd != 0) & (t > 1e-9), t, big)
    T = torch.stack([plane(1, 0.0), plane(2, -HALF), plane(0, -HALF), plane(0, HALF), plane(1, ROOM_H), plane(2, HALF)], 1)
    t, fi = T.min(1)
    face = torch.where(fi == 5, torch.full_like(fi, -1), fi)
    face = torch.where(torch.isfinite(t), face, torch.full_like(fi, -1))
    p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
    u, v = face_uv(p, face)
    return face, u, v, t


def face_normals(face):
    N = torch.tensor([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0], [-1.0, 0, 0], [0, -1.0, 0]], dtype=DT, device=face.device)
    return N[face.clamp(min=0)]


def sphere_t(o, d, lc, radius):
    """First positive hit distance of rays (o, d) on the emitter sphere at lc (inf if none)."""
    q = o - lc
    lo, hi = _roots(torch.ones_like(o[:, 0]), dot(q, d), dot(q, q) - radius ** 2)
    t = torch.where(lo > 1e-9, lo, torch.where(hi > 1e-9, hi, torch.full_like(lo, math.inf)))
    return torch.where(torch.isfinite(lo), t, torch.full_like(t, math.inf))


def external_hit(o, d, centres, radius):
    face, u, v, t = room_hit(o, d)
    for lc in centres:
        ts = sphere_t(o, d, lc, radius)
        face = torch.where(ts < t, torch.full_like(face, -1), face)
    p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
    u, v = face_uv(p, face)                    # as geom121.room_hit (u, v recomputed after blocking)
    return face, u, v, t


def first_hit(scene, o, d):
    """First visible room, dielectric or emitter intersection."""
    pl = scene
    H = HALF
    out = o[:, 2] > H
    t0 = torch.where(out, (H - o[:, 2]) / torch.where(d[:, 2] < 0, d[:, 2], -torch.ones_like(d[:, 2])), torch.zeros_like(o[:, 2]))
    p0 = o + t0[:, None] * d
    through = ~out | ((d[:, 2] < 0) & (p0[:, 0].abs() <= H) & (p0[:, 1] >= 0) & (p0[:, 1] <= ROOM_H))
    f2, u2, v2, t = room_hit(p0, d)
    tt = torch.where(through & (f2 >= 0), t + t0, torch.full_like(t, math.inf))
    ol = pl.rigid.to_local_p(o); dl = pl.rigid.to_local_d(d)
    hit, td, _ = pl.dom.enter(ol, dl)
    td = torch.where(hit, td, torch.full_like(td, math.inf))
    tl = torch.full_like(tt, math.inf); lidx = torch.full_like(f2, -1)
    for k, lc in enumerate(scene.centres):
        tk = sphere_t(o, d, lc, scene.radius)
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


@dataclass(frozen=True)
class OpticalRoom:
    """Placed optical domain, room reflectance and spherical emitters."""

    dom: object
    rigid: object
    ports: object
    lights: tuple
    radius: float
    face_rgb: tuple
    texture: np.ndarray | None = None
    tile_size: float = 0.125

    @property
    def device(self):
        return self.dom.sigma_a.device

    def tensor(self, value):
        return torch.as_tensor(value, dtype=DT, device=self.device)

    @cached_property
    def centres(self):
        return tuple(self.tensor(light['pos']) for light in self.lights)

    @cached_property
    def albedo(self):
        return self.tensor(self.face_rgb)


def rho_at(scene, face, u, v):
    """Lambert albedo [n, 3] at room points (face, u, v) of the active scene (texture on the back wall)."""
    rho = scene.albedo[face.clamp(min=0)]
    tex = scene.texture
    if tex is None:
        return rho
    T = scene.tensor(tex)
    i = torch.floor(u / scene.tile_size).long().clamp(0, T.shape[1] - 1); j = torch.floor(v / scene.tile_size).long().clamp(0, T.shape[0] - 1)
    m = face == 1
    return torch.where(m[:, None], T[j, i], rho)
