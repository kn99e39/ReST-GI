"""WL132A frames at the Blender cameras of BMW27 (640 x 360).

  python render132a.py check OUT [CAM]                       glass model against Mitsuba's own `path` integrator (native dielectrics)
  python render132a.py ref ROOT OUT SPP [CAM ...]            path-traced reference with the pass-through glass, camera events 1..96
  python render132a.py h2 ROOT CKPT OUT SPP [CAM ...]        H2 frame: EMIT + E1 + E2 traced, higher bounces read from the learned table
Light: the scene's own area light. Output: OUT/{ref,h2}_{cam:02d}.npz (linear radiance).
"""
import json
import sys
import time
from pathlib import Path

import glass132a as GL
import data132a as DA
import numpy as np
import torch

P, L3, mi, dr = GL.P, GL.L3, GL.mi, GL.dr
RES = (640, 360)
CAMS = list(json.loads((Path(DA.XML).parent / 'export_bmw118b.json').read_text())['cameras'].items())


def sensor(cam, res=RES):
    T = mi.ScalarTransform4f().look_at(origin=list(cam['origin']), target=list(cam['target']), up=list(cam['up']))
    return {'type': 'perspective', 'fov_axis': 'x', 'fov': float(cam['fov_deg']), 'to_world': T, 'sampler': {'type': 'independent'},
            'film': {'type': 'hdrfilm', 'width': res[0], 'height': res[1], 'rfilter': {'type': 'box'}, 'pixel_format': 'rgb'}}


def rays(sens, n, b, rng):
    W, H = RES
    pix = dr.arange(mi.UInt32, n * b) % n
    jx, jy = rng.next_float32(), rng.next_float32()
    pos = mi.Point2f((mi.Float(pix % W) + jx) / W, (mi.Float(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    return mi.Ray3f(ray), pix


def reference(ctx, cam, spp, seed, b=32, kmax=96):
    """-> {'EMIT', 'e1', 'e2', 'h', ...} [H, W, 3] means."""
    sens = mi.load_dict(sensor(cam)); n = RES[0] * RES[1]; acc = {}
    for launch, done in enumerate(range(0, spp, b)):
        bb = min(b, spp - done)
        sd = dr.opaque(mi.UInt64, seed * 1000003 + launch)
        rng = mi.PCG32(size=n * bb, initstate=sd, initseq=mi.UInt64(0))
        ray, pix = rays(sens, n, bb, rng)
        r0 = mi.Ray3f(ray); si = ctx.scene.ray_intersect(r0)
        em = si.emitter(ctx.scene.real).eval(si, si.is_valid())
        for i, c in enumerate((em.x, em.y, em.z)):
            buf = dr.zeros(mi.Float64, n); dr.scatter_reduce(dr.ReduceOp.Add, buf, mi.Float64(c), pix)
            acc[f'EMIT{i}'] = acc.get(f'EMIT{i}', 0.) + np.asarray(buf)
        out, _ = ctx.trace_deep(ray, rng, P.SceneLights(64), 'cam', kmax, pix, n)
        for k, v in out.items():
            acc[k] = acc.get(k, 0.) + v
    names = sorted({k[:-1] for k in acc})
    dr.flush_malloc_cache()
    return {m: np.stack([acc[f'{m}{c}'] / spp for c in range(3)], -1).reshape(RES[1], RES[0], 3).astype(np.float32) for m in names}


def check(out, ci=0, spp=2048):
    """Full image with the pass-through glass vs Mitsuba `path` on the same XML (native thin / rough dielectrics)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx = P.Ctx(P.load_scene(DA.XML)); cam = CAMS[ci][1]
    t0 = time.perf_counter(); r = reference(ctx, cam, spp, 900 + ci); t1 = time.perf_counter()
    a = sum(r.values())
    integ = mi.load_dict({'type': 'path', 'max_depth': 64, 'rr_depth': 1000})
    acc = 0.
    for i in range(16):
        acc = acc + np.asarray(mi.render(ctx.scene.real, sensor=mi.load_dict(sensor(cam)), integrator=integ, spp=spp // 8, seed=77 + i), np.float64)
    b = acc.reshape(RES[1], RES[0], 3) / 16
    t2 = time.perf_counter()
    si = ctx.scene.real.ray_intersect(rays(mi.load_dict(sensor(cam)), RES[0] * RES[1], 1, mi.PCG32(size=RES[0] * RES[1]))[0])
    th, so = ctx.scene._kind(si, mi.Bool(True)); th, so = (np.asarray(x).reshape(RES[1], RES[0]) for x in (th, so))
    s = lambda m: {'pixels': int(m.sum()), 'ours': float(a[m].mean()), 'mitsuba_path': float(b[m].mean()), 'ratio': float(a[m].mean() / b[m].mean()),
                   'median_pixel_ratio': float(np.median(a[m].sum(-1) / np.maximum(b[m].sum(-1), 1e-9)))} if m.any() else None
    rep = {'camera': CAMS[ci][0], 'all': s(np.ones_like(th)), 'no_glass_pixels': s(~(th | so)), 'thin_glass_pixels': s(th), 'headlight_glass_pixels': s(so),
           'seconds': [t1 - t0, t2 - t1]}
    print('GLASS_CHECK', json.dumps(rep, indent=1), flush=True)
    np.savez(out / f'glass_check_{ci:02d}.npz', ours=a, mitsuba=b.astype(np.float32), thin=th, solid=so)
    (out / f'glass_check_{ci:02d}.json').write_text(json.dumps(rep, indent=1))


def ref(root, out, spp, cams):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx = P.Ctx(P.load_scene(DA.XML))
    for ci in cams:
        fn = out / f'ref_{ci:02d}.npz'
        if fn.exists():
            continue
        t0 = time.perf_counter(); r = reference(ctx, CAMS[ci][1], spp, 132500 + ci)
        np.savez(fn, camera=CAMS[ci][0], spp=spp, seconds=time.perf_counter() - t0, **r)
        print('REF', ci, CAMS[ci][0], round(time.perf_counter() - t0, 1), 's', flush=True)


@torch.no_grad()
def h2(root, ckpt, out, spp, cams):
    import train132a as TR
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    be = DA.backend(root); chart = be.chart(L3.H2_BASIS)
    s, sg = be.source(P.SceneLights(64), L3.H2_BASIS)
    be.release_caches()
    st = torch.load(ckpt, map_location='cuda', weights_only=False)
    B, fl = TR.setup(Path(root) / 'relation.pt')
    model = TR.T.build_model('h2', TR.BASIS).cuda(); TR.T.set_rows(model, B.rows); model.load_state_dict(st['model']); k = float(st['k'])
    f = TR.factors(model, B.gs, TR.form_rows(model.native, B.gs))
    y, yt = TR.light_state(f, B.gs, fl, torch.as_tensor(sg, device='cuda'), B.mass)
    b = TR.blocks(TR.outgoing, B.gs.N, f['a'], y, f['phi']) / k
    tl = torch.einsum('ndcr,ncr->ndc', f['a'], yt) / k
    info = {'k': k, 'step': int(st['step']), 'single_mean': float(b.mean()), 'tail_mean': float(tl.mean()), 'single_max': float(b.max()), 'tail_max': float(tl.max())}
    print('TABLE', json.dumps(info), flush=True)
    del fl, f, B, y, yt, model
    torch.cuda.empty_cache()
    for ci in cams:
        t0 = time.perf_counter()
        fr = be.frame(P.SceneLights(64), {'b_single': b, 'tail': tl, 'chart': chart}, cam=sensor(CAMS[ci][1]), spp=spp, seed=132600 + ci, res=RES,
                      b=min(spp, 16), frozen=False)
        np.savez(out / f'h2_{ci:02d}.npz', camera=CAMS[ci][0], spp=spp, seconds=time.perf_counter() - t0, info=json.dumps(info), **fr['components'])
        print('H2', ci, CAMS[ci][0], round(time.perf_counter() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    ids = lambda x: [int(i) for i in x] or list(range(len(CAMS)))
    if c == 'check':
        check(a[0], *[int(x) for x in a[1:]])
    elif c == 'ref':
        ref(a[0], a[1], int(a[2]), ids(a[3:]))
    else:
        h2(a[0], a[1], a[2], int(a[3]), ids(a[4:]))
