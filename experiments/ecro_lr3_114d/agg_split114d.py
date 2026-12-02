"""WL114D step 5 (CPU): aggregate diag_split114d.py. For estimator X in E (exact), A (bin-averaged direction), S (patch-averaged
point), B (both): R_X = sum(thr X acc_X) / sum(thr T acc_X) over valid samples of a group (ratio to the D6 oracle table on the same
samples), overall and by v1-v2 segment length. SE over the 16 launches.
    python agg_split114d.py SPLIT_NPZ OUT_JSON
"""
import json, sys
import numpy as np

z = np.load(sys.argv[1]); out = sys.argv[2]
spp = int(z['spp']); nl = spp // 64; grp = z['grp']; n = grp.size // nl; launch = np.arange(grp.size) // n
ok = z['ok'].astype(bool); thr = z['thr']; T = (thr * z['T']).mean(1)
EDGES = [0, 0.03, 0.10, 0.30, np.inf]
res = {'spp': spp}


def ratio(m, X, acc):
    mm = m & ok & acc
    num = np.array([X[mm & (launch == i)].sum() for i in range(nl)]); den = np.array([T[mm & (launch == i)].sum() for i in range(nl)])
    r = num / np.maximum(den, 1e-30)
    return {'ratio_to_table': float(num.sum() / max(den.sum(), 1e-30)), 'se': float(r.std(ddof=1) / np.sqrt(nl)),
            'acceptance': float(acc[m & ok].mean()), 'n': int(mm.sum())}


for code, nm in ((1, 'vertical_gap'), (3, 'seat_crease'), (2, 'ring_sample')):
    g = grp == code; d = {}
    for lo, hi in [(0, np.inf)] + list(zip(EDGES[:-1], EDGES[1:])):
        m = g & (z['seg'] >= lo) & (z['seg'] < hi)
        key = 'all' if np.isinf(hi) and lo == 0 else f'{lo:g}-{hi:g}'
        d[key] = {X: ratio(m, (thr * z[X]).mean(1), z['acc' + X].astype(bool)) for X in ('E', 'A', 'S', 'B')}
        d[key]['share_of_samples'] = float((m & ok).sum() / max((g & ok).sum(), 1))
    res[nm] = d
json.dump(res, open(out, 'w'), indent=1)
for nm in ('vertical_gap', 'seat_crease', 'ring_sample'):
    print(nm)
    for key, d in res[nm].items():
        print(f"   {key:8s} samples {d['share_of_samples']:.2f}  " + '  '.join(
            f"{X}/T {d[X]['ratio_to_table']:.3f}+-{d[X]['se']:.3f} (acc {d[X]['acceptance']:.3f})" for X in ('E', 'A', 'S', 'B')))
