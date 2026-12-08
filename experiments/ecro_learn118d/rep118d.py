"""WL118D target replicas and higher-precision targets with the authenticated WL114A / WL118B generator (no estimator change).

Every target here is gen114a.deep_targets(ctx, L, spp, seed): the WL114A deep probe (field_deep, K* = 96) for one white point
light of the dataset, single = f2, global = fhF. Only the sample budget and the seeds differ from the stored datasets; the seeds
below are disjoint from every seed used before (stored data use 102,100,000-102,820,000 and 118,400,000-118,920,000).

Modes (BMW27 runs on the env117 stack through gen118b; LR3 on the transgi venv, as the stored data):
  auth    <scene> <xml> <data_root> <out_json>
          regenerate val g000 light 0 at 128 spp with its stored seed (102200 * 1000) and compare with the stored half 0
          (bitwise / rel L1), and check that two calls with one seed are bitwise equal (determinism of this path)
  reps    <scene> <xml> <data_root> <out_dir> <items lo:hi> <replicas> <spp> [deep_items lo:hi deep_replicas]
          A1 replicas: for every light of val items lo..hi, <replicas> independent estimates of <spp> each, one .npy pair per
          replica (f2_rRRR.npy, fhF_rRRR.npy; float32 (N, 64, 3)); lights of deep_items get deep_replicas instead
          seed = 1_184_100_000 + scene_off + light_index * 1000 + r      (light_index = 4 * item + j over the val split)
  items   <scene> <xml> <data_root> <out_dir> <items lo:hi> <kind> <spp>
          A3 targets for train items lo..hi in the dataset format (s copied from the stored item and checked against
          ctx.source): kind hp = one estimate of <spp> (seed 1_184_200_000 + off + 10 i + j; written to train/), kind eval =
          two independent halves of <spp> each (written to val/) (f2 / fhF from 1_184_300_000 + off + 10 i + j, f2b / fhFb from 1_184_400_000 + off + 10 i + j)
scene_off: bmw 0, lr3 50_000.  Resumable (skips existing outputs).
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = sys.argv[2] if len(sys.argv) > 2 else 'bmw'
if SCENE == 'bmw':
    sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b'))
    import gen118b  # noqa: E402,F401  (env117, optimize=False, fast118b symbolic deep loop: the WL118B generation stack)
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import gen114a as G  # noqa: E402

P = G.P
OFF = {'bmw': 0, 'lr3': 50_000}


def rng_(s):
    a, b = (int(x) for x in s.split(':'))
    return range(a, b)


def light(pos):
    return P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])


def ctx_for(xml, data_root):
    ctx = P.Ctx(P.load_scene(xml))
    z = np.load(Path(data_root) / 'geometry.npz')
    assert ctx.G.N == z['pc'].shape[0] and np.allclose(ctx.G.PC, z['pc'], atol=1e-5), 'patch layout differs from the dataset'
    return ctx, json.loads(str(z['lights']))


def save_npy(path, arr):
    tmp = str(path) + '.tmp.npy'
    np.save(tmp, np.ascontiguousarray(arr, np.float32)); os.replace(tmp, path)


def rel_l1(p, q):
    return float(np.abs(p - q).sum() / max(float(np.abs(q).sum()), 1e-30))


def auth(scene, xml, data_root, out_json):
    ctx, _ = ctx_for(xml, data_root)
    v0 = np.load(Path(data_root) / 'val' / 'g000.npz')
    pos = json.loads(str(v0['lights']))[0]
    t0 = time.perf_counter()
    f2, _, fhF = G.deep_targets(ctx, light(pos), 128, G.SPLITS['val']['seed'] * 1000)
    sec = time.perf_counter() - t0
    f2b, _, fhFb = G.deep_targets(ctx, light(pos), 128, G.SPLITS['val']['seed'] * 1000)
    res = {'scene': scene, 'seconds_128spp': sec, 'source_equal': bool(np.array_equal(ctx.source(light(pos)), v0['s'][0])),
           'repeat_call_bitwise_equal': bool(np.array_equal(f2, f2b) and np.array_equal(fhF, fhFb))}
    for nm, new, h0, h1 in (('f2', f2, v0['f2'][0], v0['f2b'][0]), ('fhF', fhF, v0['fhF'][0], v0['fhFb'][0])):
        res[nm] = {'bitwise_equal_to_stored_half0': bool(np.array_equal(new, h0)), 'rel_l1_regen_vs_stored_half0': rel_l1(new, h0),
                   'rel_l1_stored_half1_vs_half0': rel_l1(h1, h0), 'sum_regen_over_half0': float(new.sum() / h0.sum())}
    Path(out_json).write_text(json.dumps(res, indent=1))
    print('AUTH', json.dumps(res), flush=True)


def reps(scene, xml, data_root, out, items, replicas, spp, deep_items='0:0', deep_replicas='0'):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ctx, lights = ctx_for(xml, data_root)
    replicas, spp, deep_replicas = int(replicas), int(spp), int(deep_replicas)
    deep = set(rng_(deep_items))
    meta = {'scene': scene, 'spp_per_replica': spp, 'lights': {}}
    for i in rng_(items):
        for j, pos in enumerate(lights['val'][i]):
            li = 4 * i + j
            R = deep_replicas if i in deep else replicas
            d = out / f'L{li:03d}'; d.mkdir(exist_ok=True)
            meta['lights'][li] = {'item': i, 'j': j, 'pos': pos, 'replicas': R, 'seed_rule': f'1_184_100_000 + {OFF[scene]} + {li} * 1000 + r'}
            np.save(d / 's.npy', ctx.source(light(pos)))
            for r in range(R):
                if (d / f'fhF_r{r:03d}.npy').exists():
                    continue
                t0 = time.perf_counter()
                f2, _, fhF = G.deep_targets(ctx, light(pos), spp, 1_184_100_000 + OFF[scene] + li * 1000 + r)
                assert np.isfinite(f2).all() and np.isfinite(fhF).all(), 'STOP_NONFINITE_TARGET'
                save_npy(d / f'f2_r{r:03d}.npy', f2); save_npy(d / f'fhF_r{r:03d}.npy', fhF)
                print('REP', scene, li, r, '%.2f s' % (time.perf_counter() - t0), flush=True)
            (out / 'reps_meta.json').write_text(json.dumps(meta, indent=1))
    print('REPS_DONE', flush=True)


def items(scene, xml, data_root, out, item_range, kind, spp):
    sub = 'train' if kind == 'hp' else 'val'                  # hp: training format; eval: validation format (two halves)
    out = Path(out); (out / sub).mkdir(parents=True, exist_ok=True)
    ctx, lights = ctx_for(xml, data_root)
    spp = int(spp); data_root = Path(data_root)
    for f in ('geometry.npz', 'geometry.json'):
        if not (out / f).exists():
            os.symlink(data_root / f, out / f)
    for i in rng_(item_range):
        fn = out / sub / f'g{i:03d}.npz'
        if fn.exists():
            continue
        z = np.load(data_root / 'train' / f'g{i:03d}.npz')
        ls = json.loads(str(z['lights']))
        assert ls == lights['train'][i]
        t0 = time.perf_counter()
        d = {'lights': json.dumps(ls), 's': z['s'], 'K_star': G.KSTAR, 'spp': spp, 'kind': kind}
        f2, fhF, f2b, fhFb = [], [], [], []
        for j, pos in enumerate(ls):
            assert np.array_equal(ctx.source(light(pos)), z['s'][j]), 'source differs from the stored item'
            if kind == 'hp':
                a, _, c = G.deep_targets(ctx, light(pos), spp, 1_184_200_000 + OFF[scene] + 10 * i + j); f2.append(a); fhF.append(c)
            else:
                a, _, c = G.deep_targets(ctx, light(pos), spp, 1_184_300_000 + OFF[scene] + 10 * i + j); f2.append(a); fhF.append(c)
                a, _, c = G.deep_targets(ctx, light(pos), spp, 1_184_400_000 + OFF[scene] + 10 * i + j); f2b.append(a); fhFb.append(c)
        d.update(f2=np.stack(f2), fhF=np.stack(fhF))
        if f2b:
            d.update(f2b=np.stack(f2b), fhFb=np.stack(fhFb))
        assert all(np.isfinite(v).all() for v in d.values() if isinstance(v, np.ndarray) and v.dtype.kind == 'f'), 'STOP_NONFINITE_TARGET'
        np.savez(str(fn) + '.tmp.npz', **d); os.replace(str(fn) + '.tmp.npz', fn)
        print('ITEM', scene, kind, i, '%.1f s' % (time.perf_counter() - t0), flush=True)
    print('ITEMS_DONE', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    {'auth': auth, 'reps': reps, 'items': items}[mode](*sys.argv[2:])
    sys.stdout.flush(); os._exit(0)
