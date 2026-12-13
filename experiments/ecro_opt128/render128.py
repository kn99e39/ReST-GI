"""WL128 Stage D / E rendering: Mitsuba references and native-rule images on the D01 room, plus the optical component read out of
receiver maps at the camera.

Images (camera V0 / V1 of D01, pinhole, fov 46 deg along x, box pixel filter):
  Q   independent physical reference: Mitsuba 3.5.1 'path' (smooth / rough sphere, slab: the D01 reference integrator) or 'volpath'
      (tinted prism: homogeneous absorbing interior medium sigma_t = sigma_a, albedo 0), max depth 64, no Russian roulette
  N   native ECRO estimand: tracer_d01.Ctx.render_b (pt86 rules: NEE only, opaque shadow rays, a transmission or a back-face hit ends
      the path, no emission at hits); events 1 / 2 / 3+ (R0) reported separately (LOW = 1 + 2)
  OPT optical component of an arm read from its receiver maps:
      OPT1  light -> optical-domain excursion -> Lambert receiver x1 (camera vertex 1): rho(x1) / pi E_arm(x1)
      OPT2  ... -> receiver x2 (camera vertex 2, reached from x1 by cosine sampling; read through HIGH at x2):
            rho(x1) rho(x2) / pi E_arm(x2)
      Camera / cosine rays that hit the optical domain or the emitter contribute nothing (glass-address transport is outside the
      evaluated scope and stays in the residual).
  frame(arm) = N + OPT1(arm) + OPT2(arm); residual = Q - N - OPT(B0) (families outside the scope: optical transport after >= 2
  diffuse bounces, room light entering the domain, camera-seen domain).
Event ownership: native N contains no light-side delta family (NEE through the domain is occluded, emission at hits is not counted),
so OPT adds a disjoint set of paths. R0 event order of OPT1: R 2, T R^k T k + 3; OPT2 adds 1. R1 (one excursion = one event): OPT1 2,
OPT2 3.
"""
import math, os, sys, time
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault('D01_LOOP_RECORD', '0')          # required on the local RTX 5080 (tracer_d01 header)
import optics128 as O
import scene128 as S
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ecro_d01'))
import tracer_d01 as TD  # noqa: E402  (imported unchanged; scene_dict is wrapped below for the prism)
import mitsuba as mi  # noqa: E402
import drjit as dr  # noqa: E402

G = S.G
C = S.C
DT, DEV = O.DT, O.DEV
_ORIG_SCENE_DICT = TD.scene_dict
MESH_DIR = Path(__file__).resolve().parents[2] / 'results' / 'opt128' / 'meshes'


def cfg_of(pl, lt):
    """D01-style configuration of a placement (sphere / slab use the unchanged D01 shapes; the prism is an extension)."""
    d = pl.dom
    if d.name in ('SPH', 'RSPH'):
        obj = {'shape': 'sphere', 'kind': 'rough' if d.alpha > 0 else 'diel', 'c': pl.rigid.t.tolist()}
    elif d.name == 'SLAB':
        R = pl.rigid.R
        yaw = math.atan2(R[0, 2], R[0, 0])
        assert np.allclose(R, O.rot_y(yaw), atol=1e-12)
        obj = {'shape': 'slab', 'kind': 'diel', 'c': pl.rigid.t.tolist(), 'yaw': yaw}
    else:
        import mitsuba_check128 as MC
        V, Tr = MC.prism_mesh_world(pl)
        MESH_DIR.mkdir(parents=True, exist_ok=True)
        fn = MESH_DIR / f'prism_{S.sha_obj(pl.ident())}.obj'
        if not fn.exists():
            with open(fn, 'w') as fh:
                for v in V:
                    fh.write(f'v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n')
                for a, b, c in Tr:
                    fh.write(f'f {a + 1} {b + 1} {c + 1}\n')
        obj = {'shape': 'prism', 'kind': 'diel', 'c': pl.rigid.t.tolist(), 'mesh': str(fn), 'sigma_a': d.sigma_a.cpu().numpy().tolist()}
    return {'object': obj, 'lights': [lt]}


def scene_dict128(cfg, cam='V0', res=256, spp=64, seed=0, integrator='path'):
    """tracer_d01.scene_dict + the WL128 prism (flat-shaded OBJ, smooth dielectric, homogeneous absorbing interior medium)."""
    o = cfg['object']
    if o['shape'] != 'prism':
        return _ORIG_SCENE_DICT(cfg, cam, res, spp, seed, integrator)
    tmp = dict(cfg); tmp['object'] = {'shape': 'none', 'kind': 'none', 'c': [0.0, -10.0, 0.0]}
    d = _ORIG_SCENE_DICT(tmp, cam, res, spp, seed, integrator)
    d['object'] = {'type': 'obj', 'filename': o['mesh'], 'face_normals': True, 'bsdf': TD.material('diel'),
                   'interior': {'type': 'homogeneous', 'sigma_t': {'type': 'rgb', 'value': [x / max(o['sigma_a']) for x in o['sigma_a']]},
                                'scale': max(o['sigma_a']), 'albedo': 0.0}}
    return d


TD.scene_dict = scene_dict128


def integrator_of(pl):
    return 'volpath' if pl.dom.name == 'PRISM' else 'path'


Q_CHUNK = 128      # spp per Mitsuba pass at 256^2: one 1024-spp wavefront at 256^2 exhausts the 16 GB card (677 s vs 2 s at 128)
N_CHUNK = 64       # spp per native pass at 256^2 (tracer_d01 default)


def chunk_for(res, base):
    """Constant path count per pass (base spp at 256^2): the wavefront state scales with pixels x spp, and at 512^2 a 128-spp
    pass spills the 16 GB card into shared memory. Pass splitting changes only the seed partition of the estimate."""
    return max(1, int(base * (256 * 256) // (res * res)))


def reference_q(pl, lt, cam, res, spp, seed):
    return TD.reference(cfg_of(pl, lt), cam, res, spp, seed, integrator_of(pl), chunk=chunk_for(res, Q_CHUNK))


def native_n(pl, lt, cam, res, spp, seed):
    ctx = TD.Ctx(cfg_of(pl, lt), cam, res)
    return ctx.render_b(spp, seed, chunk=chunk_for(res, N_CHUNK))      # [res, res, 4, 3]: events 1, 2, 3+ and total


# ------------------------------------------------------------------------------------------------ analytic camera
def cam_frame(cam):
    c = C.CAMERAS[cam]
    o = np.asarray(c['o'], float); tg = np.asarray(c['t'], float)
    fw = tg - o; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 1.0, 0]); rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    return o, fw, rt, up, math.tan(math.radians(c['fov']) / 2)


def cam_rays(cam, res, spp, gen):
    """Jittered pinhole rays (box filter): pixel (row j, column i), row 0 at the top (geom121.camera_rays convention)."""
    o, fw, rt, up, th = cam_frame(cam)
    n = res * res * spp
    pix = torch.arange(res * res, device=DEV).repeat_interleave(spp)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    x = ((pix % res).to(DT) + u[:, 0]) / res * 2 - 1
    y = ((pix // res).to(DT) + u[:, 1]) / res * 2 - 1
    D = O.t3(fw)[None] + (x * th)[:, None] * O.t3(rt)[None] - (y * th)[:, None] * O.t3(up)[None]
    return O.t3(o)[None].expand(n, 3), O.normalize(D), pix


def first_hit(pl, lt, o, d):
    """(class, face, u, v, point): class 0 domain, 1 room face, 2 emitter, -1 miss."""
    # geom121.room_hit assumes an origin inside the room: rays from outside (the camera, z > HALF) are advanced to the open front
    # plane first and are lost if they do not pass through the opening
    H = G.HALF
    out = o[:, 2] > H
    t0 = torch.where(out, (H - o[:, 2]) / torch.where(d[:, 2] < 0, d[:, 2], -torch.ones_like(d[:, 2])), torch.zeros_like(o[:, 2]))
    p0 = o + t0[:, None] * d
    through = ~out | ((d[:, 2] < 0) & (p0[:, 0].abs() <= H) & (p0[:, 1] >= 0) & (p0[:, 1] <= G.ROOM_H))
    face, u, v, t = G.room_hit(p0, d, None)
    face = torch.where(through, face, torch.full_like(face, -1))
    t = torch.where(through, t + t0, torch.full_like(t, math.inf))
    lc = O.t3(lt['pos'])
    q = o - lc
    lo, hi = G._roots(torch.ones_like(t), O.dot(q, d), O.dot(q, q) - S.R_LIGHT ** 2)
    tl = torch.where(lo > 1e-9, lo, torch.where(hi > 1e-9, hi, torch.full_like(lo, math.inf)))
    ol = pl.rigid.to_local_p(o); dl = pl.rigid.to_local_d(d)
    hit, td, _ = pl.dom.enter(ol, dl)
    td = torch.where(hit, td, torch.full_like(td, math.inf))
    tt = torch.where(face >= 0, t, torch.full_like(t, math.inf))
    best = torch.minimum(torch.minimum(tt, tl), td)
    cls = torch.full_like(face, -1)
    cls = torch.where(torch.isfinite(best) & (best == tt), torch.ones_like(cls), cls)
    cls = torch.where(torch.isfinite(best) & (best == tl), torch.full_like(cls, 2), cls)
    cls = torch.where(torch.isfinite(best) & (best == td), torch.zeros_like(cls), cls)
    p = o + torch.where(torch.isfinite(best), best, torch.zeros_like(best))[:, None] * d
    return cls, face, u, v, p


def rho_of(face):
    return O.t3(S.FACE_RGB)[face.clamp(min=0)]


def opt_readout(pl, lt, cam, res, maps, spp1=16, spp2=256, seed=0):
    """maps: {arm: flux maps [NFAM (+1), NBIN, 3] (estimate, CPU or GPU)}. Returns {arm: OPT [2 (OPT1, OPT2), NFAM, res, res, 3]} and
    the primary class / hit-point maps of the view."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    E = {a: (m[:S.NFAM].double().to(DEV) / (S.HB_R ** 2)) for a, m in maps.items()}
    out = {a: torch.zeros((2, S.NFAM, res * res, 3), dtype=DT, device=DEV) for a in maps}
    # OPT1 + primary class
    o, d, pix = cam_rays(cam, res, spp1, g)
    cls, face, u, v, p = first_hit(pl, lt, o, d)
    idx = S.bin_index(torch.where(cls == 1, face, torch.full_like(face, -1)), u, v)
    ok = idx >= 0
    rho = rho_of(face)
    for a in maps:
        for k in range(S.NFAM):
            val = torch.zeros((o.shape[0], 3), dtype=DT, device=DEV)
            val[ok] = rho[ok] / math.pi * E[a][k][idx[ok]]
            out[a][0, k].index_add_(0, pix, val / spp1)
    clsmap = torch.zeros((res * res, 4), dtype=DT, device=DEV)
    clsmap.index_add_(0, pix, torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).to(DT) / spp1)
    pmap = torch.zeros((res * res, 3), dtype=DT, device=DEV); pmap.index_add_(0, pix, p / spp1)
    # OPT2: x1 on a room face, one cosine-sampled direction per sample
    per = max(1, spp2 // spp1)
    for r in range(per):
        o, d, pix = cam_rays(cam, res, spp1, g)
        cls, face, u, v, p = first_hit(pl, lt, o, d)
        m1 = cls == 1
        nrm = face_normals(face)
        uu = torch.rand((o.shape[0], 2), generator=g, dtype=DT, device=DEV)
        d2 = G.cosine_dir(nrm, uu[:, 0], uu[:, 1])
        o2 = p + 1e-7 * nrm
        cls2, face2, u2, v2, p2 = first_hit(pl, lt, o2, d2)
        idx2 = S.bin_index(torch.where(m1 & (cls2 == 1), face2, torch.full_like(face2, -1)), u2, v2)
        ok2 = idx2 >= 0
        thr = rho_of(face) * rho_of(face2) / math.pi
        for a in maps:
            for k in range(S.NFAM):
                val = torch.zeros((o.shape[0], 3), dtype=DT, device=DEV)
                val[ok2] = thr[ok2] * E[a][k][idx2[ok2]]
                out[a][1, k].index_add_(0, pix, val / (spp1 * per))
    res_ = {a: x.view(2, S.NFAM, res, res, 3).cpu().numpy() for a, x in out.items()}
    return res_, clsmap.view(res, res, 4).cpu().numpy(), pmap.view(res, res, 3).cpu().numpy()


def face_normals(face):
    N = torch.tensor([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0], [-1.0, 0, 0], [0, -1.0, 0]], dtype=DT, device=DEV)
    return N[face.clamp(min=0)]


def camera_check(pl, lt, cam, n=1 << 20, seed=5):
    """Exact per-ray camera convention check: identical film positions through Mitsuba's sensor.sample_ray + scene.ray_intersect vs the
    analytic cam_rays + first_hit (rays that leave through the open front / hit a wall's outer face are excluded: zero radiance in both)."""
    d = scene_dict128(cfg_of(pl, lt), cam, 64, 1, 0, None)
    sc = mi.load_dict(d)
    sensor = sc.sensors()[0]
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    f = torch.rand((n, 2), generator=g, dtype=DT, device=DEV)
    o, fw, rt, up, th = cam_frame(cam)
    D = O.t3(fw)[None] + ((f[:, 0] * 2 - 1) * th)[:, None] * O.t3(rt)[None] - ((f[:, 1] * 2 - 1) * th)[:, None] * O.t3(up)[None]
    cls, face, u, v, p = first_hit(pl, lt, O.t3(o)[None].expand(n, 3), O.normalize(D))
    fx = mi.Float(f[:, 0].float().cpu().numpy()); fy = mi.Float(f[:, 1].float().cpu().numpy())
    ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f(fx, fy), mi.Point2f(0.5, 0.5))
    si = sc.ray_intersect(ray)
    pm = torch.tensor(np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], -1), dtype=DT, device=DEV)
    valid = torch.tensor(np.array(si.is_valid()), device=DEV)
    sel = (cls >= 0) & valid
    err = (pm - p).norm(dim=-1)[sel]
    return {'n': n, 'n_compared': int(sel.sum()), 'analytic_hit_mitsuba_miss': int(((cls >= 0) & ~valid).sum()),
            'median_m': float(err.median()), 'p99_m': float(torch.quantile(err[:1 << 20].float(), 0.99)), 'max_m': float(err.max()),
            'frac_gt_1mm': float((err > 1e-3).double().mean())}
