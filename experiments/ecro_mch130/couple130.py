"""WL130 exterior sources and the opaque -> dielectric extension (BOUNCE), plus the near-critical TIR beam witnesses.

BOUNCE path family: emitter -> room Lambert surface x (one diffuse event; the light -> x segment is occluded by the optical domain,
native ECRO 'glass as occluder' semantics, so light reaching x through the domain belongs to another family) -> optical-domain entry
-> internal composition -> exit -> room receivers.
  Opaque outgoing state of the room (physical opaque response, Lambert): radiance L(x) = rho(x) / pi E_dir(x) per 3.125 cm receiver
  cell (RoomState; E_dir by stratified light-cone sampling with domain occlusion). This is the opaque H2 outgoing state in its
  scalar (cell-constant, Lambertian) functional form.
  Gather coupling C_ext(room -> domain): exterior incident atoms on the domain boundary (area-uniform point y, cosine-distributed
  outward direction w, flux = L(x(y, w)) pi A / n), x = first room hit along w (emitter-blocked rays carry no flux).
  bounce_exact: the same estimator with E_dir(x) evaluated at the hit point itself (one light-cone sample with occlusion): the
  oracle input of the path family (no opaque-state discretisation).
  bounce_forward: an independent forward estimator of the same family (emitter photons -> room hit -> cosine Lambert bounce ->
  domain entry), used only to qualify bounce_exact.
"""
import math
import numpy as np
import torch

import optics128 as O
import scene128 as S
import compose130 as K

G = S.G
C = S.C
DT, DEV = O.DT, O.DEV
FACE_N = torch.tensor([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0], [-1.0, 0, 0], [0, -1.0, 0]], dtype=DT, device=DEV)


def face_rgb(face):
    return O.t3(S.FACE_RGB)[face.clamp(min=0)]


def light_irradiance(pl, lt, x, nrm, gen):
    """One-sample unbiased direct irradiance from the sphere emitter at room points x (normal nrm), the optical domain occluding."""
    lc = O.t3(lt['pos'])[None].expand_as(x)
    u = torch.rand((x.shape[0], 2), generator=gen, dtype=DT, device=DEV)
    w, Om = G.cone_sample(x, lc, u[:, 0], u[:, 1])
    cs = O.dot(nrm, w).clamp(min=0.0)
    ol = pl.rigid.to_local_p(x); dl = pl.rigid.to_local_d(w)
    hit, t, _ = pl.dom.enter(ol, dl)
    dist = torch.linalg.norm(lc - x, dim=-1)
    vis = ~(hit & (t < dist))
    return (cs * Om * vis.to(DT))[:, None] * O.t3(lt['L'])[None, :]


def coarse_cells():
    """(face, u, v) centre and extent of every 3.125 cm receiver cell, in scene128.flat_pool order."""
    out = []
    h = S.HB_R * K.F3
    for fc in range(5):
        nu, nv = S.FACE_NB[fc][0] // K.F3, S.FACE_NB[fc][1] // K.F3
        iv, iu = np.meshgrid(np.arange(nv), np.arange(nu), indexing='ij')
        out.append((fc, iu.reshape(-1), iv.reshape(-1), h))
    return out


class RoomState:
    """Opaque outgoing state of the room: Lambert radiance per 3.125 cm cell [NC3, 3] (physical opaque response)."""

    def __init__(self, pl, lt, m_per_cell, gen):
        L = torch.zeros((K.NC3, 3), dtype=DT, device=DEV)
        off = 0
        s = int(round(math.sqrt(m_per_cell)))
        for fc, iu, iv, h in coarse_cells():
            n = iu.size
            iu_t = torch.as_tensor(iu, device=DEV).repeat_interleave(s * s); iv_t = torch.as_tensor(iv, device=DEV).repeat_interleave(s * s)
            jj = torch.arange(s * s, device=DEV).repeat(n)
            ju = (jj % s).to(DT); jv = (jj // s).to(DT)
            r = torch.rand((n * s * s, 2), generator=gen, dtype=DT, device=DEV)
            u = (iu_t.to(DT) + (ju + r[:, 0]) / s) * h; v = (iv_t.to(DT) + (jv + r[:, 1]) / s) * h
            x = G.uv_to_world(fc, u, v)
            nrm = FACE_N[fc].expand_as(x)
            E = light_irradiance(pl, lt, x, nrm, gen)
            cell = off + torch.arange(n, device=DEV).repeat_interleave(s * s)
            L.index_add_(0, cell, E / (s * s))
            L[off:off + n] *= O.t3(S.FACE_RGB[fc])[None] / math.pi
            off += n
        self.L = L
        self.m_per_cell = s * s

    def lookup(self, face, u, v):
        idx = S.bin_index(face, u, v)
        out = torch.zeros((face.shape[0], 3), dtype=DT, device=DEV)
        ok = idx >= 0
        out[ok] = self.L[K.LUT3[idx[ok]]]
        return out


def bounce_atoms(pl, lt, n, gen, room=None):
    """Exterior incident atoms of the BOUNCE family on the domain boundary: (P, face, d_in, flux). room = RoomState (opaque H2 state,
    gather coupling) or None (exact per-hit E_dir: oracle input)."""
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
        nrm = FACE_N[face.clamp(min=0)]
        Lx = face_rgb(face) / math.pi * light_irradiance(pl, lt, x, nrm, gen)
    flux = Lx * (math.pi * pl.ports.area / n)
    flux = torch.where(ok[:, None], flux, torch.zeros_like(flux))
    keep = flux.sum(1) > 0
    return Pb[keep], f[keep], -wl[keep], flux[keep]


def bounce_forward(pl, lt, n, gen):
    """Independent forward estimator: emitter photons (uniform on the sphere, cosine about its normal, total power L pi 4 pi R^2)
    -> first room hit (photons whose segment crosses the domain are dropped: other family) -> cosine Lambert bounce (weight rho)
    -> domain entry. Returns entering atoms (P, face, d_in, flux)."""
    R = C.R_LIGHT
    lc = O.t3(lt['pos'])
    u = torch.rand((n, 4), generator=gen, dtype=DT, device=DEV)
    z = 1 - 2 * u[:, 0]; ph = 2 * math.pi * u[:, 1]; r = torch.sqrt(torch.clamp(1 - z * z, min=0.0))
    nrm = torch.stack([r * torch.cos(ph), z, r * torch.sin(ph)], -1)
    o = lc[None] + R * nrm
    d = G.cosine_dir(nrm, u[:, 2], u[:, 3])
    face, uu, vv, t = G.room_hit(o, d)
    ok = (face >= 0) & torch.isfinite(t)
    hit, td, _ = pl.dom.enter(pl.rigid.to_local_p(o), pl.rigid.to_local_d(d))
    ok &= ~(hit & (td < t))
    x = o + torch.where(ok, t, torch.zeros_like(t))[:, None] * d
    power = O.t3(lt['L']) * (math.pi * 4 * math.pi * R * R)
    w0 = face_rgb(face) * (power / n)[None, :]
    n2 = FACE_N[face.clamp(min=0)]
    u2 = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    d2 = G.cosine_dir(n2, u2[:, 0], u2[:, 1])
    ol = pl.rigid.to_local_p(x + 1e-9 * n2); dl = pl.rigid.to_local_d(d2)
    hit2, t2, f2 = pl.dom.enter(ol, dl)
    xo = x + 1e-9 * n2
    _, _, _, troom = G.room_hit(xo, d2)
    q = xo - lc[None]
    lo, hi = G._roots(torch.ones_like(troom), O.dot(q, d2), O.dot(q, q) - R * R)
    te = torch.where(lo > 1e-9, lo, torch.where(hi > 1e-9, hi, torch.full_like(hi, math.inf)))
    te = torch.where(torch.isfinite(lo), te, torch.full_like(te, math.inf))
    # the bounce ray must reach the domain before any room face and before the emitter
    reach = ok & hit2 & (t2 < troom) & (t2 < te)
    P = ol + t2[:, None] * dl
    return P[reach], f2[reach], dl[reach], w0[reach]


# ------------------------------------------------------------------------------------------------ near-critical TIR beams (PRISM)
def tir_beams(pl, offsets_deg=(1.0, -1.0), phi=1.0, radius=0.005, y_frac=0.35):
    """Collimated beams entering the prism's leg_left so that the first interior incidence on the hypotenuse is theta_c +- offset
    (offset > 0: total internal reflection; < 0: partial transmission near the critical angle). Returns ([beams world], info)."""
    assert pl.dom.name == 'PRISM'
    V = O.prism_vertices(); a = O.PRISM_A
    ior = pl.dom.ior
    th_c = math.degrees(math.asin(1.0 / ior))
    beams, info = [], []
    for off in offsets_deg:
        th_h = th_c + off
        dlt = math.radians(45.0 - th_h)                         # interior direction (cos dlt, sin dlt, 0): hypotenuse incidence 45 - dlt
        d_int = np.array([math.cos(dlt), math.sin(dlt), 0.0])
        th_o = math.asin(min(1.0, ior * math.sin(dlt)))
        d_out = np.array([math.cos(th_o), math.sin(th_o), 0.0])
        p = np.array([V[0][0], V[0][1] + y_frac * a, 0.0])         # on leg_left (x = A.x)
        o = p - 0.5 * d_out
        ow = pl.rigid.to_world_p(O.t3(o)[None])[0].cpu().numpy(); dw = pl.rigid.to_world_d(O.t3(d_out)[None])[0].cpu().numpy()
        beams.append({'o': ow.tolist(), 'd': dw.tolist(), 'r': radius, 'phi': [phi] * 3})
        # verification: actual first interior hypotenuse incidence of the central ray
        P0 = O.t3(p)[None]; D0 = O.t3(d_out)[None]
        n0 = pl.dom.normal(P0, torch.tensor([1], device=DEV))
        _, w_t, _ = O.smooth_interact(D0, n0, False, ior)
        t, f2 = pl.dom.leave(P0, w_t)
        P2 = P0 + t[:, None] * w_t
        n2 = pl.dom.normal(P2, f2)
        th_act = math.degrees(math.acos(float(O.dot(w_t, n2)[0])))
        info.append({'offset_deg': off, 'theta_c_deg': th_c, 'theta_target_deg': th_h, 'theta_actual_deg': th_act,
                     'first_interior_face': int(f2[0]), 'outside_incidence_deg': math.degrees(th_o)})
    return beams, info
