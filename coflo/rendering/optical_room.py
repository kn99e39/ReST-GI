"""Independent pinhole camera readout of the optical room's receiver state."""

import math

import numpy as np
import torch

from ..geometry.convex import cosine_dir, normalize
from ..geometry.optical_room import face_normals, first_hit, rho_at
from ..transport.receivers import bin_index
from .dielectric import smooth_chain

DT = torch.float64


def as_double(value, device):
    return torch.as_tensor(value, dtype=DT, device=device)


def cam_frame(cam):
    c = cam
    o = np.asarray(c['o'], float); tg = np.asarray(c['t'], float)
    fw = tg - o; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 1.0, 0]); rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    return o, fw, rt, up, math.tan(math.radians(c['fov']) / 2)


def cam_rays(cam, res, spp, gen):
    device = gen.device
    """Jittered pinhole rays (box filter): pixel (row j, column i), row 0 at the top (geom121.camera_rays convention)."""
    o, fw, rt, up, th = cam_frame(cam)
    n = res * res * spp
    pix = torch.arange(res * res, device=device).repeat_interleave(spp)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=device)
    x = ((pix % res).to(DT) + u[:, 0]) / res * 2 - 1
    y = ((pix // res).to(DT) + u[:, 1]) / res * 2 - 1
    D = as_double(fw, device)[None] + (x * th)[:, None] * as_double(rt, device)[None] - (y * th)[:, None] * as_double(up, device)[None]
    return as_double(o, device)[None].expand(n, 3), normalize(D), pix


def cam_chunks(cam, res, spp, gen, sub=16):
    """Jittered pinhole rays (render128.cam_rays convention) in chunks of sub samples per pixel."""
    device = gen.device
    o, fw, rt, up, th = cam_frame(cam)
    done = 0
    while done < spp:
        b = min(sub, spp - done)
        n = res * res * b
        pix = torch.arange(res * res, device=device).repeat_interleave(b)
        u = torch.rand((n, 2), generator=gen, dtype=DT, device=device)
        x = ((pix % res).to(DT) + u[:, 0]) / res * 2 - 1
        y = ((pix // res).to(DT) + u[:, 1]) / res * 2 - 1
        D = as_double(fw, device)[None] + (x * th)[:, None] * as_double(rt, device)[None] - (y * th)[:, None] * as_double(up, device)[None]
        yield as_double(o, device)[None].expand(n, 3), normalize(D), pix
        done += b


def read_room(scene, cam, res, Es, spp1=16, spp2=256, seed=0):
    """render128.opt_readout with rho_at and every emitter sphere (identical RNG use; plain room + one light: identical values).
    Es: {arm: {'fix': [NBIN, 3], 'bounce': [NBIN, 3]}} irradiance. Returns ({arm: {kind: [res, res, 2 (OPT1, OPT2), 3]}}, clsmap
    [res, res, 4] (miss, domain, room, emitter fractions), pmap)."""
    device = scene.device
    g = torch.Generator(device=device); g.manual_seed(seed)
    out = {a: {k: torch.zeros((2, res * res, 3), dtype=DT, device=device) for k in e} for a, e in Es.items()}
    o, d, pix = cam_rays(cam, res, spp1, g)
    cls, face, u, v, p, _ = first_hit(scene, o, d)
    idx = bin_index(torch.where(cls == 1, face, torch.full_like(face, -1)), u, v)
    ok = idx >= 0
    rho = rho_at(scene, face, u, v)
    for a, e in Es.items():
        for k, E in e.items():
            val = torch.zeros((o.shape[0], 3), dtype=DT, device=device)
            val[ok] = rho[ok] / math.pi * E[idx[ok]]
            out[a][k][0].index_add_(0, pix, val / spp1)
    clsmap = torch.zeros((res * res, 4), dtype=DT, device=device)
    clsmap.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp1)
    pmap = torch.zeros((res * res, 3), dtype=DT, device=device); pmap.index_add_(0, pix, p / spp1)
    per = max(1, spp2 // spp1)
    for r in range(per):
        o, d, pix = cam_rays(cam, res, spp1, g)
        cls, face, u, v, p, _ = first_hit(scene, o, d)
        m1 = cls == 1
        nrm = face_normals(face)
        uu = torch.rand((o.shape[0], 2), generator=g, dtype=DT, device=device)
        d2 = cosine_dir(nrm, uu[:, 0], uu[:, 1])
        o2 = p + 1e-7 * nrm
        cls2, face2, u2, v2, p2, _ = first_hit(scene, o2, d2)
        idx2 = bin_index(torch.where(m1 & (cls2 == 1), face2, torch.full_like(face2, -1)), u2, v2)
        ok2 = idx2 >= 0
        thr = rho_at(scene, face, u, v) * rho_at(scene, face2, u2, v2) / math.pi
        for a, e in Es.items():
            for k, E in e.items():
                val = torch.zeros((o.shape[0], 3), dtype=DT, device=device)
                val[ok2] = thr[ok2] * E[idx2[ok2]]
                out[a][k][1].index_add_(0, pix, val / (spp1 * per))
    res_ = {a: {k: x.view(2, res, res, 3).permute(1, 2, 0, 3).cpu().numpy() for k, x in e.items()} for a, e in out.items()}
    return res_, clsmap.view(res, res, 4).cpu().numpy(), pmap.view(res, res, 3).cpu().numpy()


def read_through_dielectric(scene, cam, res, spp, seed, Ks, Es, *, samples_per_chunk=4):
    """Lens-first pixels: smooth camera-side chain of every arm (shared analytic kinematics, arm weights), OPT1 of the arm's FIX
    irradiance at the exits' room hits. Returns ({arm: [res, res, 3]}, cover [res, res, 4], truncated {arm: [3]}, invocations)."""
    device = scene.device
    g = torch.Generator(device=device); g.manual_seed(seed)
    npx = res * res
    img = {a: torch.zeros((npx, 3), dtype=DT, device=device) for a in Ks}
    cover = torch.zeros((npx, 4), dtype=DT, device=device)
    trunc = {a: torch.zeros(3, dtype=DT, device=device) for a in Ks}; calls = {a: 0 for a in Ks}
    for o, d, pix in cam_chunks(cam, res, spp, g, sub=samples_per_chunk):
        cls, face, u, v, p, lidx = first_hit(scene, o, d)
        cover.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp)
        dm = cls == 0
        if not bool(dm.any()):
            continue
        ol = scene.rigid.to_local_p(o[dm]); dl = scene.rigid.to_local_d(d[dm]); pixd = pix[dm]
        ex, tr, cl = smooth_chain(scene.dom, Ks, ol, dl)
        for a in Ks:
            trunc[a] += tr[a]; calls[a] += cl[a]
        Pe, w, tag, sid, plen, thr = ex.cat()
        if Pe.shape[0] == 0:
            continue
        ow = scene.rigid.to_world_p(Pe); ww = scene.rigid.to_world_d(w)
        c2, f2, u2, v2, p2, _ = first_hit(scene, ow + 1e-7 * ww, ww)
        idx = bin_index(torch.where(c2 == 1, f2, torch.full_like(f2, -1)), u2, v2); ok = idx >= 0
        rho = rho_at(scene, f2, u2, v2)
        px = pixd[sid]
        for a in Ks:
            val = torch.zeros((Pe.shape[0], 3), dtype=DT, device=device)
            val[ok] = rho[ok] / math.pi * Es[a][idx[ok]]
            img[a].index_add_(0, px, thr[a] * val / spp)
    sh = lambda x: x.view(res, res, -1).cpu().numpy()
    return {a: sh(x) for a, x in img.items()}, sh(cover), {a: v.tolist() for a, v in trunc.items()}, calls
