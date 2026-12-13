"""WL128 Stage A: independent physical check of the B0 oracle with Mitsuba 3.5.1 (cuda_ad_rgb, loop recording off on the 5080).

Independent of optics128 / scene128 in: geometry (Mitsuba intersection of its analytic sphere / cube / triangle-mesh prism and the
room rectangles), interface physics (Mitsuba 'dielectric' / 'roughdielectric' BSDF sampling in importance transport mode, stochastic
R / T selection), source sampling (emitter-side: uniform point on the light sphere, direction uniform in the cone of the domain's
bounding sphere) and family classification (counted along each stochastic photon path). Shared with the oracle: the receiver bin
layout and Beer attenuation law exp(-sigma_a t) applied per interior segment (Mitsuba's 'path'-free walk has no medium here).

Estimand: flux deposited on the room faces by light that interacted with the optical domain at least once, split by family
(R / TT / TRT / TRkT) — the oracle's receiver maps.
"""
import math, os, sys, time
from pathlib import Path
import numpy as np
import torch

import optics128 as O
import scene128 as S

import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr
dr.set_flag(dr.JitFlag.LoopRecord, False)

F, U, I32, B_ = mi.Float, mi.UInt32, mi.Int32, mi.Bool
C = S.C


def prism_mesh_world(pl):
    """Triangle mesh of the prism domain in world coordinates (vertices from optics128.prism_vertices, the 5 planar faces)."""
    V2 = O.prism_vertices(); l = O.PRISM_LEN
    V = np.array([[x, y, -l / 2] for x, y in V2] + [[x, y, l / 2] for x, y in V2])         # 0..2 back cap, 3..5 front cap
    T = [(0, 2, 1), (3, 4, 5),                                                             # caps (orientation fixed below)
         (0, 1, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2), (1, 2, 5), (1, 5, 4)]
    Vw = (pl.rigid.R @ V.T).T + pl.rigid.t
    c = Vw.mean(0)
    T2 = []
    for a, b, cc in T:                                                                     # outward winding
        n = np.cross(Vw[b] - Vw[a], Vw[cc] - Vw[a])
        T2.append((a, b, cc) if n @ (Vw[a] - c) > 0 else (a, cc, b))
    return Vw.astype(np.float32), np.array(T2, np.uint32)


def domain_bsdf(dom):
    if dom.alpha > 0:
        return {'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': dom.alpha, 'int_ior': dom.ior, 'ext_ior': 1.0}
    return {'type': 'dielectric', 'int_ior': dom.ior, 'ext_ior': 1.0}


def build_scene(pl, lt):
    T = mi.ScalarTransform4f
    d = {'type': 'scene'}
    for (name, c, u, v, hu, hv, nu, nv, m) in C.rects():
        n = np.cross(u, v)
        M = np.eye(4); M[:3, 0] = u * hu; M[:3, 1] = v * hv; M[:3, 2] = n; M[:3, 3] = c
        d[name] = {'type': 'rectangle', 'to_world': T(M.tolist()), 'bsdf': {'type': 'diffuse'}}
    d['light'] = {'type': 'sphere', 'center': lt['pos'], 'radius': S.R_LIGHT, 'bsdf': {'type': 'diffuse', 'reflectance': 0.0}}
    dom = pl.dom
    if dom.name in ('SPH', 'RSPH'):
        d['object'] = {'type': 'sphere', 'center': pl.rigid.t.tolist(), 'radius': O.R_SPH, 'bsdf': domain_bsdf(dom)}
    elif dom.name == 'SLAB':
        M = np.eye(4); M[:3, :3] = pl.rigid.R @ np.diag(O.SLAB_HALF); M[:3, 3] = pl.rigid.t
        d['object'] = {'type': 'cube', 'to_world': T(M.tolist()), 'bsdf': domain_bsdf(dom)}
    else:
        V, Tr = prism_mesh_world(pl)
        mdir = Path(__file__).resolve().parents[2] / 'results' / 'opt128' / 'meshes'; mdir.mkdir(parents=True, exist_ok=True)
        fn = mdir / f'prism_{S.sha_obj(pl.ident())}.obj'
        with open(fn, 'w') as fh:
            for v in V:
                fh.write(f'v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n')
            for a, b, c in Tr:
                fh.write(f'f {a + 1} {b + 1} {c + 1}\n')
        d['object'] = {'type': 'obj', 'filename': str(fn), 'face_normals': True, 'bsdf': domain_bsdf(dom)}
    return mi.load_dict(d)


def run(pl, lt, n_photons, seed, batch=1 << 22, maxd=64):
    sc = build_scene(pl, lt)
    shapes = {s.id(): s for s in sc.shapes()}
    obj = mi.ShapePtr(shapes['object'])
    rect_ptrs = [mi.ShapePtr(shapes[r[0]]) for r in C.rects()]
    ctx = mi.BSDFContext(mi.TransportMode.Importance)
    cL = np.asarray(lt['pos'], float); Lrgb = np.asarray(lt['L'], float)
    Pw = pl.world_points(40000).cpu().numpy()
    cD = Pw.mean(0); rD = float(np.linalg.norm(Pw - cD, axis=1).max()) * 1.02 + 1e-3
    sig = [float(x) for x in pl.dom.sigma_a.cpu().numpy()]
    maps = torch.zeros((2, S.NFAM, S.NBIN, 3), dtype=torch.float64, device=O.DEV)
    stats = {'hit_object': 0, 'deposit_rgb': np.zeros(3), 'emitted_rgb': np.zeros(3)}
    t0 = time.time()
    for h in range(2):
        done = 0; launch = 0
        while done < n_photons // 2:
            nb = min(batch, n_photons // 2 - done)
            sampler = mi.load_dict({'type': 'independent'}); sampler.seed((seed * 7919 + h * 104729 + launch) % 2147483647, nb)
            # emitter-side sampling: point on the light sphere (area-uniform), direction uniform in the bounding-sphere cone
            u1, u2 = sampler.next_1d(), sampler.next_1d()
            z = 1 - 2 * u1; r = dr.safe_sqrt(1 - z * z); ph = 2 * math.pi * u2
            nl = mi.Vector3f(r * dr.cos(ph), r * dr.sin(ph), z)
            pL = mi.Point3f(*cL) + S.R_LIGHT * nl
            wc = mi.Point3f(*cD) - pL; dist = dr.norm(wc); wc = wc / dist
            sin_m = dr.minimum(rD / dist, 1.0); cos_m = dr.safe_sqrt(1 - sin_m * sin_m)
            v1, v2 = sampler.next_1d(), sampler.next_1d()
            ct = 1 - v1 * (1 - cos_m); st = dr.safe_sqrt(1 - ct * ct); pp = 2 * math.pi * v2
            fr = mi.Frame3f(wc)
            wdir = fr.to_world(mi.Vector3f(st * dr.cos(pp), st * dr.sin(pp), ct))
            cosl = dr.dot(nl, wdir)
            Om = 2 * math.pi * (1 - cos_m)
            wgt = dr.select(cosl > 0, cosl * Om * (4 * math.pi * S.R_LIGHT ** 2) / (n_photons // 2), 0.0)
            ray = mi.Ray3f(pL + nl * 1e-5, wdir)
            thr = mi.Color3f(Lrgb[0], Lrgb[1], Lrgb[2]) * wgt
            active = cosl > 0
            nint = U(0); fam = I32(-1); nrefl_in = U(0); inside = B_(False)
            stats["emitted_rgb"] += np.array(thr, np.float64).sum(0)
            for depth in range(maxd):
                si = sc.ray_intersect(ray, active)
                valid = active & si.is_valid()
                on_obj = valid & dr.eq(si.shape, obj)
                # Beer attenuation along an interior segment (the ray hits the object from the inside)
                from_in = on_obj & (dr.dot(ray.d, si.n) > 0)
                att = mi.Color3f(dr.exp(-sig[0] * si.t), dr.exp(-sig[1] * si.t), dr.exp(-sig[2] * si.t))
                thr = dr.select(from_in, thr * att, thr)
                # room / light hit: deposit if the photon interacted with the object (nint > 0), then stop
                room = valid & ~on_obj & (nint > 0)
                dr.eval(si.p, thr, fam, room)
                if dr.any(room):
                    m = np.array(room, bool)
                    ri = np.full(m.shape, -1, np.int64)
                    for k, rp in enumerate(rect_ptrs):
                        ri = np.where(np.array(dr.eq(si.shape, rp), bool), k, ri)
                    m &= ri >= 0
                    pn = np.array(si.p, np.float64)[m]; tn = np.array(thr, np.float64)[m]; fn_ = np.array(fam, np.int64)[m]
                    pt = torch.as_tensor(pn, device=O.DEV); face = torch.as_tensor(ri[m], device=O.DEV)
                    u, v = S.G.face_uv(pt, face)
                    idx = S.bin_index(face, u, v)
                    tt = torch.as_tensor(tn, device=O.DEV); ft = torch.as_tensor(fn_, device=O.DEV)
                    ok = (idx >= 0) & (ft >= 0)
                    stats['deposit_rgb'] += tt[ok].sum(0).cpu().numpy()
                    for k in range(S.NFAM):
                        mk = ok & (ft == k)
                        maps[h, k].index_add_(0, idx[mk], tt[mk])
                active &= on_obj
                if not dr.any(active):
                    break
                bsdf = si.bsdf(ray)
                bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
                refl = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Reflection)
                # family bookkeeping: first interaction reflection -> R; transmission in -> count internal reflections until exit
                first = active & dr.eq(nint, 0)
                fam = dr.select(first & refl, I32(0), fam)
                nrefl_in = dr.select(active & ~first & refl & from_in, nrefl_in + 1, nrefl_in)
                exit_now = active & ~first & ~refl & from_in
                fam = dr.select(exit_now, I32(dr.minimum(nrefl_in, 2) + 1), fam)
                nint = dr.select(active, nint + 1, nint)
                thr = thr * bw
                active &= dr.any(dr.neq(bw, 0.0))
                ray = si.spawn_ray(si.to_world(bs.wo))
                sampler.schedule_state()
                dr.eval(ray, thr, active, nint, fam, nrefl_in)
            done += nb; launch += 1
    return {'maps': maps, 'seconds': time.time() - t0, 'n_photons': int(n_photons), 'seed': int(seed),
            'deposit_rgb': stats['deposit_rgb'].tolist(), 'emitted_rgb': stats['emitted_rgb'].tolist(), 'bound': [cD.tolist(), rD]}
