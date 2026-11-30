"""WL114C higher-precision physical probes (Stage A / D; Mitsuba 3.6.4 TransGI venv, local): the light positions of WL114A validation
items ITEMS regenerated with gen114a's own deep-target function (same camera-event probe, K* = 96) at 2 x SPP samples with fresh
seeds 114300000 + 1000 i + 10 j + h. Separates finite-sample zeros of the 2 x 128-spp validation targets from zero expectation, and
gives low-noise targets for the weak-transport / leakage evaluation. Also stores the source encoding s (must equal the val item's).

  python hp114c.py <scene.xml> <data_root> <out_dir> SPP ITEM [ITEM ...]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import gen114a as G  # noqa: E402

xml, root, out, spp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
items = [int(x) for x in sys.argv[5:]]
out.mkdir(parents=True, exist_ok=True)
ctx = G.P.Ctx(G.P.load_scene(xml))
lights = json.loads(str(np.load(root / 'geometry.npz')['lights']))['val']
for i in items:
    fn = out / f'hp_val{i:03d}_spp{spp}.npz'
    if fn.exists():
        continue
    ti = time.perf_counter(); d = {k: [] for k in ('s', 'f2', 'fh', 'fhF', 'f2b', 'fhb', 'fhFb')}
    for j, pos in enumerate(lights[i]):
        L = G.P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])
        d['s'].append(ctx.source(L))
        for h, suf in ((0, ''), (1, 'b')):
            a, b, cF = G.deep_targets(ctx, L, spp, 114300000 + 1000 * i + 10 * j + h)
            d['f2' + suf].append(a); d['fh' + suf].append(b); d['fhF' + suf].append(cF)
    d = {k: np.stack(v) for k, v in d.items()}
    ref = np.load(root / 'val' / f'g{i:03d}.npz')
    d['s_equals_val_item'] = np.array(bool(np.array_equal(d['s'], ref['s'])))
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind == 'f'), 'STOP_NONFINITE_TARGET'
    np.savez(str(fn) + '.tmp.npz', lights=json.dumps(lights[i]), spp=spp, K_star=G.KSTAR, **d); os.replace(str(fn) + '.tmp.npz', fn)
    print('HP', i, round(time.perf_counter() - ti, 1), 's_equal', bool(d['s_equals_val_item']), flush=True)
print('HP_DONE', flush=True)
os._exit(0)
