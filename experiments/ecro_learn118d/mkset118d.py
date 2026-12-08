"""WL118D: build a validation-format target set from A1 replicas (CPU).

For each val item i of the A1 range: the four lights' replicas are split into even (half 0) and odd (half 1) replicas;
f2 / fhF = mean of the even replicas, f2b / fhFb = mean of the odd replicas (independent halves; 2 x 2,048 spp for 64 replicas of
64 spp, 2 x 8,192 for 256); s from the stored source vector. geometry.npz / .json are linked from the dataset.

    python mkset118d.py <reps_dir> <data_root> <out_dir> <items lo:hi>
"""
import json, os, sys
from pathlib import Path

import numpy as np


def main(reps_dir, data_root, out, item_range):
    reps_dir, data_root, out = Path(reps_dir), Path(data_root), Path(out)
    (out / 'val').mkdir(parents=True, exist_ok=True)
    for f in ('geometry.npz', 'geometry.json'):
        if not (out / f).exists():
            os.symlink(data_root / f, out / f)
    meta = json.loads((reps_dir / 'reps_meta.json').read_text())['lights']
    lo, hi = (int(x) for x in item_range.split(':'))
    info = {}
    for i in range(lo, hi):
        fn = out / 'val' / f'g{i:03d}.npz'
        if fn.exists():
            continue
        d = {k: [] for k in ('s', 'f2', 'fhF', 'f2b', 'fhFb')}
        ls = []
        for j in range(4):
            li = 4 * i + j; m = meta[str(li)]; R = m['replicas']; ld = reps_dir / f'L{li:03d}'
            ls.append(m['pos'])
            d['s'].append(np.load(ld / 's.npy'))
            for nm in ('f2', 'fhF'):
                ev = sum(np.load(ld / f'{nm}_r{r:03d}.npy').astype(np.float64) for r in range(0, R, 2)) / (R // 2)
                od = sum(np.load(ld / f'{nm}_r{r:03d}.npy').astype(np.float64) for r in range(1, R, 2)) / (R // 2)
                d[nm].append(ev.astype(np.float32)); d[nm + 'b'].append(od.astype(np.float32))
            info[li] = {'replicas_per_half': R // 2, 'spp_per_half': 64 * (R // 2)}
        np.savez(str(fn) + '.tmp.npz', lights=json.dumps(ls), **{k: np.stack(v) for k, v in d.items()})
        os.replace(str(fn) + '.tmp.npz', fn)
        print('SET', i, flush=True)
    (out / 'set_meta.json').write_text(json.dumps({'source': str(reps_dir), 'halves': info}, indent=1))
    print('MKSET_DONE', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
