"""WL114D step 3 (CPU): aggregate diag_crease.py output.
Per group (1 vertical gap, 3 seat crease, 2 ring sample): throughput-weighted table readout thr*B_D6[pid2, bin2] (= hl at D6) vs
pointwise thr*L(v2 -> v1, camera events 3..6), overall, by v1-v2 segment length and by same-patch / same-object v2.
Uncertainty: standard deviation over the 16 launches (independent seeds) / sqrt(16).
    python agg114d.py DIAG_NPZ OUT_JSON
"""
import json, sys
import numpy as np

z = np.load(sys.argv[1]); out = sys.argv[2]
grp, ok = z['grp'], z['ok'].astype(bool)
thr, T, L = z['thr'], z['T'], z['Lpt']
spp = int(z['spp']); PB = 64; nl = spp // PB
n = grp.size // nl; launch = np.arange(grp.size) // n
cT = (thr * T).mean(1) * ok; cP = (thr * L).mean(1) * ok          # RGB mean, per sample
seg = z['seg']; same_p = z['samepatch'].astype(bool) & ok; same_o = z['sameobj'].astype(bool) & ok
EDGES = [0, 0.01, 0.03, 0.10, 0.30, np.inf]                         # scene units (m)
res = {'spp': spp, 'launches': nl, 'segment_edges_m': [e if np.isfinite(e) else 'inf' for e in EDGES]}


def stat(m):
    a = np.array([cT[m & (launch == i)].sum() for i in range(nl)]); b = np.array([cP[m & (launch == i)].sum() for i in range(nl)])
    r = b / np.maximum(a, 1e-30)
    return {'n': int(m.sum()), 'table_sum_per_launch': float(a.mean()), 'pointwise_sum_per_launch': float(b.mean()),
            'pointwise_over_table': float(b.sum() / max(a.sum(), 1e-30)), 'ratio_se': float(r.std(ddof=1) / np.sqrt(nl))}


for code, nm in ((1, 'vertical_gap'), (3, 'seat_crease'), (2, 'ring_sample')):
    g = grp == code; npx = g.sum() / spp
    d = {'pixels': int(round(npx)),
         'table_hl_mean': float(cT[g].sum() / g.sum()), 'pointwise_mean': float(cP[g].sum() / g.sum()),
         'all': stat(g), 'by_segment': {}, 'same_patch': stat(g & same_p), 'other_patch_same_object': stat(g & same_o & ~same_p),
         'other_object': stat(g & ok & ~same_o)}
    tot = cP[g].sum()
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = g & ok & (seg >= lo) & (seg < hi)
        s = stat(m); s['share_of_pointwise'] = float(cP[m].sum() / max(tot, 1e-30)); s['share_of_samples'] = float(m.sum() / max(g.sum(), 1))
        s['table_deficit_share'] = float((cP[m].sum() - cT[m].sum()) / max(cP[g].sum() - cT[g].sum(), 1e-30))
        d['by_segment'][f'{lo:g}-{hi:g}'] = s
    d['share_samples_same_patch'] = float(same_p[g].mean()); d['share_samples_same_object'] = float(same_o[g].mean())
    res[nm] = d
json.dump(res, open(out, 'w'), indent=1)
for nm in ('vertical_gap', 'seat_crease', 'ring_sample'):
    d = res[nm]
    print(f"{nm}: px {d['pixels']} table {d['table_hl_mean']:.4f} pointwise {d['pointwise_mean']:.4f} "
          f"P/T {d['all']['pointwise_over_table']:.3f}+-{d['all']['ratio_se']:.3f} same-patch {d['share_samples_same_patch']:.2f} same-obj {d['share_samples_same_object']:.2f}")
    for k, s in d['by_segment'].items():
        print(f"   seg {k:9s} samples {s['share_of_samples']:.2f} pointwise share {s['share_of_pointwise']:.2f} "
              f"P/T {s['pointwise_over_table']:.3f}+-{s['ratio_se']:.3f} deficit share {s['table_deficit_share']:.2f}")
    for k in ('same_patch', 'other_patch_same_object', 'other_object'):
        s = d[k]; print(f"   {k:24s} n {s['n']} P/T {s['pointwise_over_table']:.3f}+-{s['ratio_se']:.3f}")
