"""WL132A data: BMW27 with pass-through glass. Same light rule, seeds, probe estimators and functional source as WL114A / WL132.

  python data132a.py geometry ROOT                        -> ROOT/geometry.npz (gen114a tables), ROOT/relation.pt (H2 records)
  python data132a.py items ROOT SPLIT I0:I1[:STEP]        -> ROOT/SPLIT/g###.pt
Item file (torch.save): s, f2, fh [L, N, 64, 3] float32 (fh = probe events 3..95), sigma [L, N, 9, 64, 3] float16 x sigma_scale[L],
  samples in (patch, bin, m) order: q [L, N, 64, m, 4] uint16 (u, v, tz, tp) / 65535, val [L, N, 64, m, 3] float16 x val_scale[L],
  ok [L, N, 64, m] bool; lights, seeds.
"""
import json
import os
import sys
import time
from pathlib import Path

import glass132a as GL
import numpy as np
import torch

P, L3, G, C = GL.P, GL.L3, GL.G, GL.L3.C
XML = os.environ.get('WL132A_XML') or str(Path.home() / 'bmw27_scenes' / 'scene_v2_original' / 'scene_bmw118b_smooth.xml')
SPLITS = {'train': dict(items=128, spp=64, seed=102100), 'val': dict(items=8, spp=128, seed=102200)}
M = 4


def geometry(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    ctx = P.Ctx(P.load_scene(XML))
    t0 = time.perf_counter()
    hit, dbin, _ = ctx.state_rays()
    rows, spec = G.encoder_rows(ctx)
    ev = G.emitter_centroid(ctx)
    ctl = G.sample_lights(ctx, np.random.default_rng(102900), 2, [ev])
    lights = {}
    for sp, c in SPLITS.items():
        L = G.sample_lights(ctx, np.random.default_rng(c['seed']), c['items'] * 4, [ev] + ctl)
        lights[sp] = [L[i * 4:(i + 1) * 4] for i in range(c['items'])]
    g = ctx.G
    np.savez(root / 'geometry.npz', pc=g.PC, pn=g.PN, pt=g.PT, parea=g.PAREA, pmat=g.PMAT, pobj=g.POBJ, pside=g.PSIDE, hit=hit, dbin=dbin,
             rows=rows, lights=json.dumps(lights), evaluation_light_centroid=ev)
    (root / 'geometry.json').write_text(json.dumps({'N': g.N, 'xml': XML, 'glass': [(x[2], 'thin' if x[1] else 'single') for x in ctx.scene.glass],
                                                    'hit_frac': float((hit >= 0).mean()), 'objects_spec': spec, 'layout': g.summary(),
                                                    'seconds': time.perf_counter() - t0}, indent=1))
    print('GEOMETRY N', g.N, 'glass', len(ctx.scene.glass), 'hit', float((hit >= 0).mean()), round(time.perf_counter() - t0, 1), 's', flush=True)
    del ctx
    be = backend(root)
    rel = be.relation(L3.H2_BASIS, save=root / 'relation.pt', dev=None)
    st = rel.stats
    (root / 'relation.json').write_text(json.dumps({'relation': st, 'geo_identity': be.geo_identity, 'mass': be.chart(L3.H2_BASIS).stats['mass']},
                                                   indent=1, default=str))
    print('RELATION', st['mismatch_count'], 'mismatches', round(st['seconds'], 1), 's', flush=True)


def backend(root, **kw):
    return L3.LR3Backend(dict(xml=XML, data=str(root), **kw))


def f16(x):
    """[L, ...] float -> (float16 array, scale [L]) with the light's maximum mapped to 3e4."""
    m = np.abs(x).reshape(len(x), -1).max(1).clip(1e-30) / 3e4
    return (x / m.reshape((-1,) + (1,) * (x.ndim - 1))).astype(np.float16), m.astype(np.float64)


def item(be, sp, i, lights, spp, root):
    seed0 = SPLITS[sp]['seed'] * 1000 + i * 10
    out = {k: [] for k in ('s', 'f2', 'fh', 'sigma', 'q', 'val', 'ok')}
    T = [0., 0., 0.]
    chart = be.chart(L3.H2_BASIS); N = be.N
    for j, pos in enumerate(lights):
        L = P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])
        t0 = time.perf_counter()
        s, sg = be.source(L, L3.H2_BASIS)
        t1 = time.perf_counter()
        f2, _, fhF = G.deep_targets(be.ctx, L, spp, seed0 + j)
        t2 = time.perf_counter()
        r = be.probe_samples(L, M, seed0 + j + L3.SC_SEED_OFFSET, b=M, kmax=2)['samples']
        assert np.array_equal(r['slot'], np.tile(np.arange(N * 64), M))
        pid = torch.as_tensor(r['slot'] // 64, device='cuda')
        u, v = chart.uv(pid, torch.as_tensor(r['p'], device='cuda'))
        tz, tp = (torch.as_tensor(np.array(r[k]), device='cuda').double() for k in ('tz', 'tp'))
        q = (torch.stack([u, v, tz, tp], 1).clamp(0, 1) * 65535).round().to(torch.int32).cpu().numpy().astype(np.uint16)
        rs = lambda x: np.moveaxis(x.reshape((M, N, 64) + x.shape[1:]), 0, 2)
        out['s'].append(s); out['sigma'].append(sg); out['f2'].append(f2); out['fh'].append(fhF)
        out['q'].append(rs(q)); out['val'].append(rs(r['val'] * r['ok'][:, None])); out['ok'].append(rs(r['ok']))
        t3 = time.perf_counter()
        T = [T[0] + t1 - t0, T[1] + t2 - t1, T[2] + t3 - t2]
    d = {k: np.stack(v) for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in d.values()), 'STOP_NONFINITE_TARGET'
    d['sigma'], ss = f16(d['sigma']); d['val'], vs = f16(d['val'])
    d = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}
    d.update(sigma_scale=torch.tensor(ss), val_scale=torch.tensor(vs), lights=json.dumps(lights), seed0=seed0, spp=spp)
    fn = Path(root) / sp / f'g{i:03d}.pt'
    tmp = fn.with_name(fn.name + f'.{os.getpid()}.tmp'); torch.save(d, tmp); os.replace(tmp, fn)
    return T


def items(root, sp, spec):
    root = Path(root); (root / sp).mkdir(exist_ok=True)
    be = backend(root)
    assert be.geo_identity['pc'] < 1e-9 and be.geo_identity['pmat_equal']
    lights = json.loads(str(be.npz['lights']))[sp]
    a = [int(x) if x else None for x in spec.split(':')]
    for i in range(len(lights))[slice(*a)]:
        if (root / sp / f'g{i:03d}.pt').exists():
            continue
        t0 = time.perf_counter()
        T = item(be, sp, i, lights[i], int(os.environ.get('WL132A_SPP', SPLITS[sp]['spp'])), root)
        print('ITEM', sp, i, round(time.perf_counter() - t0, 1), 's; source / deep / samples', [round(x, 1) for x in T], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'geometry':
        geometry(sys.argv[2])
    else:
        items(*sys.argv[2:5])
