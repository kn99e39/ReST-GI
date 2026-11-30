"""WL114A execution helper (GPU utilisation; no scientific change): generates items of one split with gen114a's own functions, seeds
and file format, in forward or reverse order, so that it can run beside the frozen chain's gen114a process. Every item is
deterministic in its own seed; existing files are skipped; a private temporary name avoids collisions; the frozen chain then skips
the items this helper wrote.
  python gen114a_par.py <scene.xml> <out_root> <split> [reverse]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen114a as G  # noqa: E402

xml, root, sp = sys.argv[1], sys.argv[2], sys.argv[3]
rev = len(sys.argv) > 4 and sys.argv[4] == 'reverse'
gfile = os.path.join(root, 'geometry.npz')
while not os.path.exists(gfile):              # written by the frozen chain's gen114a process
    time.sleep(5)
time.sleep(5)
ctx = G.P.Ctx(G.P.load_scene(xml))
z = np.load(gfile); lights = json.loads(str(z['lights']))
c = G.SPLITS[sp]
od = os.path.join(root, sp); os.makedirs(od, exist_ok=True)
order = list(enumerate(lights[sp]))
for i, ls in (reversed(order) if rev else order):
    fn = os.path.join(od, f'g{i:03d}.npz')
    if os.path.exists(fn):
        continue
    ti = time.perf_counter()
    s, f2, fh, fhF, f2b, fhb, fhFb = [], [], [], [], [], [], []
    for j, pos in enumerate(ls):
        L = G.P.Lights([{'pos': pos, 'rgb': [G.INTENSITY] * 3}])
        s.append(ctx.source(L))
        seed = c['seed'] * 1000 + i * 10 + j
        a, b, cF = G.deep_targets(ctx, L, c['spp'], seed)
        f2.append(a); fh.append(b); fhF.append(cF)
        if c['halves'] == 2:
            a, b, cF = G.deep_targets(ctx, L, c['spp'], seed + 500000)
            f2b.append(a); fhb.append(b); fhFb.append(cF)
    if os.path.exists(fn):                     # the frozen process finished the same item meanwhile
        continue
    d = {'lights': json.dumps(ls), 's': np.stack(s), 'f2': np.stack(f2), 'fh': np.stack(fh), 'fhF': np.stack(fhF), 'K_star': G.KSTAR}
    if f2b:
        d.update(f2b=np.stack(f2b), fhb=np.stack(fhb), fhFb=np.stack(fhFb))
    assert all(np.isfinite(v).all() for v in d.values() if isinstance(v, np.ndarray)), 'STOP_NONFINITE_TARGET'
    np.savez(fn + '.par.tmp.npz', **d); os.replace(fn + '.par.tmp.npz', fn)
    print('GENPAR', sp, i, round(time.perf_counter() - ti, 2), flush=True)
