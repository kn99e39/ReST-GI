"""WL114D robustness check (CPU, post hoc, labelled): the fixed residual-percentile groups include a few non-sofa pixels
(group 1: 27 px at x >= 450 on the vase / wall edge, 16 px at x < 250; group 3: 10 px outside x 150..400). Recompute the key
quantities on sofa-only subsets: group 1 with 250 <= x < 300, group 3 with 150 <= x < 400.
    python robust114d.py REPO OUT_JSON
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd

repo, out = Path(sys.argv[1]), sys.argv[2]
R = repo / 'results' / 'ecro_lr3_114d'
g = np.load(R / 'crease_groups.npy'); H, W = g.shape
X = np.tile(np.arange(W), (H, 1))
sofa = {1: (g == 1) & (X >= 250) & (X < 300), 3: (g == 3) & (X >= 150) & (X < 400)}
box = np.zeros(g.shape, bool); box[140:260, 80:500] = True
res = {'subset_rule': 'group 1: 250 <= x < 300; group 3: 150 <= x < 400', 'pixels': {k: int(v.sum()) for k, v in sofa.items()}}

# (a) split-half component ratios on the sofa-only subset (pixels from the fixed groups; readout halves measured separately)
ref = np.load(repo / 'results' / 'ecro_lr3_114c' / 'analysis' / 'wl114c_maps.npz')['ref65_gi'].mean(-1)
hD = [np.load(repo / f'results/ecro_lr3_114a/primary/eval/oracle_D6_spp512_h{i}.npz') for i in (0, 1)]
a2 = np.load(repo / 'results/ecro_lr3_114a/qual/a2_halves.npz')
pw = (0.5 * (a2['h_0'] + a2['h_1'])).mean(-1)
crease_any = (g == 1) | (g == 3)
res['component_ratio_crease_over_ring'] = {}
for code, nm in ((1, 'vertical_gap_sofa'), (3, 'seat_crease_sofa')):
    seg = sofa[code]; dd = nd.distance_transform_edt(~seg); ring = (dd >= 4) & (dd <= 10) & ~crease_any & box
    d = {'ref65_total': float(ref[seg].mean() / ref[ring].mean()), 'pointwiseD6_h': float(pw[seg].mean() / pw[ring].mean())}
    for h in (0, 1):   # each readout half on its own: selection used the mean of both halves, so this is in-sample for hl
        a = hD[h]['hl'].mean(-1); d[f'tableD6_hl_h{h}'] = float(a[seg].mean() / a[ring].mean())
    res['component_ratio_crease_over_ring'][nm] = d


# (b) GPU outputs restricted to the subset (pixel index reconstructed from the deterministic lane order)
def lane_pix(npz):
    z = np.load(npz); spp = int(z['spp']); nl = spp // 64
    rs = np.random.default_rng(114)
    pc = np.flatnonzero((g == 1) | (g == 3)); pr = np.flatnonzero(g == 2); pr = np.sort(rs.choice(pr, size=min(1500, pr.size), replace=False))
    pix = np.concatenate([pc, pr]); lp = np.tile(np.repeat(pix, 64), nl)
    assert lp.size == z['grp'].size and np.array_equal(g.ravel()[lp], z['grp'])
    return z, lp, nl


z, lp, nl = lane_pix(R / 'diag_crease_spp1024.npz')
if 'pix' in z.files:
    assert np.array_equal(z['pix'], lp)
ok = z['ok'].astype(bool); cT = (z['thr'] * z['T']).mean(1) * ok; cP = (z['thr'] * z['Lpt']).mean(1) * ok
res['pointwise_over_table'] = {}
for code, nm in ((1, 'vertical_gap_sofa'), (3, 'seat_crease_sofa')):
    m = sofa[code].ravel()[lp]; near = m & ok & (z['seg'] < 0.10)
    res['pointwise_over_table'][nm] = {'all': float(cP[m].sum() / cT[m].sum()),
                                       'deficit_share_within_10cm': float((cP[near].sum() - cT[near].sum()) / (cP[m].sum() - cT[m].sum()))}
z, lp, nl = lane_pix(R / 'diag_split_spp1024.npz')
ok = z['ok'].astype(bool); T = (z['thr'] * z['T']).mean(1)
res['split_ratio_to_table'] = {}
for code, nm in ((1, 'vertical_gap_sofa'), (3, 'seat_crease_sofa')):
    m = sofa[code].ravel()[lp] & ok; d = {}
    for e in ('E', 'A', 'S', 'B'):
        acc = z['acc' + e].astype(bool); X = (z['thr'] * z[e]).mean(1)
        d[e] = float(X[m & acc].sum() / T[m & acc].sum())
    res['split_ratio_to_table'][nm] = d
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
