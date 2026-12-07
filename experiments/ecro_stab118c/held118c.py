"""WL118C Stage D fresh held-out point lights (never read before the candidate is frozen).

The stage-A design measurements (noise118c / bias118c) read the target halves of every existing validation item (no model), so the
existing validation lights are not held out from the mechanism's design. This script draws new lights with the unchanged WL114A
rule (gen114a.sample_lights: free space, 0.3 m from the evaluation-light centroid, the control lights, every existing train / val /
test light and each other) from a fresh seed, and writes items in the validation format (4 lights, two independent halves of
128 spp, full depth K* = 96, gen114a.deep_targets).

Generator check (written first, to held_check.json): validation item g000 light 0 regenerated on this machine with its original
seed (102200 * 1000) and compared with the stored halves (bitwise, or statistically: rel L1 to stored half 0 vs the stored
half-vs-half rel L1, and the totals).

    BMW27 (env117 stack):  python held118c.py bmw <scene.xml> <data_root> <out_dir> <items> <seed>
    LR3   (transgi venv):  python held118c.py lr3 <scene.xml> <data_root> <out_dir> <items> <seed>
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
scene = sys.argv[1]
if scene == 'bmw':
    sys.path.insert(0, str(HERE.parent / 'ecro_bmw118b'))
    import gen118b  # noqa: E402,F401  (env117, optimize=False, fast118b symbolic deep loop: the WL118B generation stack)
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import gen114a as G  # noqa: E402

P = G.P


def rel_l1(p, q):
    return float(np.abs(p - q).sum() / max(float(np.abs(q).sum()), 1e-30))


def main(scene, xml, data_root, out, n_items, seed):
    data_root, out = Path(data_root), Path(out); out.mkdir(parents=True, exist_ok=True)
    n_items, seed = int(n_items), int(seed)
    ctx = P.Ctx(P.load_scene(xml))
    z = np.load(data_root / 'geometry.npz')
    assert ctx.G.N == z['pc'].shape[0] and np.allclose(ctx.G.PC, z['pc'], atol=1e-5), 'patch layout differs from the training data'
    lights = json.loads(str(z['lights']))
    ev = G.emitter_centroid(ctx)
    old = [p for sp in lights.values() for it in sp for p in it]
    chk = out / 'held_check.json'
    if not chk.exists():
        v0 = np.load(data_root / 'val' / 'g000.npz')
        L = P.Lights([{'pos': json.loads(str(v0['lights']))[0], 'rgb': [G.INTENSITY] * 3}])
        t0 = time.perf_counter()
        f2, fh, fhF = G.deep_targets(ctx, L, G.SPLITS['val']['spp'], G.SPLITS['val']['seed'] * 1000)
        res = {'seconds': time.perf_counter() - t0, 'source_equal': bool(np.array_equal(ctx.source(L), v0['s'][0]))}
        for nm, new, h0, h1 in (('f2', f2, v0['f2'][0], v0['f2b'][0]), ('fhF', fhF, v0['fhF'][0], v0['fhFb'][0])):
            res[nm] = {'bitwise_equal_to_stored_half0': bool(np.array_equal(new, h0)), 'rel_l1_regen_vs_half0': rel_l1(new, h0),
                       'rel_l1_half1_vs_half0': rel_l1(h1, h0), 'sum_regen_over_half0': float(new.sum() / h0.sum()),
                       'sum_half1_over_half0': float(h1.sum() / h0.sum())}
        chk.write_text(json.dumps(res, indent=1))
        print('CHECK', json.dumps(res), flush=True)
    rng = np.random.default_rng(seed)
    new = G.sample_lights(ctx, rng, n_items * 4, [ev] + old)
    items = [new[i * 4:(i + 1) * 4] for i in range(n_items)]
    (out / 'held_lights.json').write_text(json.dumps({'seed': seed, 'items': items, 'rule': 'gen114a.sample_lights, avoid = evaluation centroid + all existing lights'}, indent=1))
    od = out / 'val'; od.mkdir(exist_ok=True)
    for i, ls in enumerate(items):
        fn = od / f'g{i:03d}.npz'
        if fn.exists():
            continue
        t0 = time.perf_counter()
        s, f2, fh, fhF, f2b, fhb, fhFb = [], [], [], [], [], [], []
        for j, pos in enumerate(ls):
            L = P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])
            s.append(ctx.source(L))
            sd = seed * 1000 + i * 10 + j
            a, b, cF = G.deep_targets(ctx, L, 128, sd); f2.append(a); fh.append(b); fhF.append(cF)
            a, b, cF = G.deep_targets(ctx, L, 128, sd + 500000); f2b.append(a); fhb.append(b); fhFb.append(cF)
        d = {'lights': json.dumps(ls), 's': np.stack(s), 'f2': np.stack(f2), 'fh': np.stack(fh), 'fhF': np.stack(fhF), 'K_star': G.KSTAR,
             'f2b': np.stack(f2b), 'fhb': np.stack(fhb), 'fhFb': np.stack(fhFb)}
        assert all(np.isfinite(v).all() for v in d.values() if isinstance(v, np.ndarray)), 'STOP_NONFINITE_TARGET'
        np.savez(str(fn) + '.tmp.npz', **d); os.replace(str(fn) + '.tmp.npz', fn)
        print('HELD', i, '%.1f s' % (time.perf_counter() - t0), flush=True)
    # geometry for train102.geostate (read-only copy of the training geometry: same patches, same relations)
    for f in ('geometry.npz', 'geometry.json'):
        dst = out / f
        if not dst.exists() and (data_root / f).exists():
            os.symlink(data_root / f, dst)
    print('HELD_DONE', flush=True)
    sys.stdout.flush(); os._exit(0)


if __name__ == '__main__':
    main(*sys.argv[1:])
