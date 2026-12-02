"""WL114D step 1 (CPU, existing frozen arrays only): crease / ring ratios of GI and its components.

Per group (1 vertical gap, 3 seat crease), ring = pixels 4..10 px from that group's own pixels inside the box, not crease.
'in_sample' uses the fixed groups file, whose pixels were selected on the same oracle_F readout noise (seeds 5001 / 5002): its
readout e2 / hl values are selection-biased low. 'split_half_s{0,1}' selects the crease on readout half s with the same rule and
evaluates the readout components on the other half (pointwise / deep96 have independent seeds and use both halves).
Components: Ref-65 total GI; deep96 physical (2 x 1024 spp) total, e2 and events >= 3; oracle-table readouts (D6 and F) e2 and
hl; pointwise physical D6 (a2 halves) e2 and h (camera events 3..6); learned VDEN F 10202 total.
    python decompose114d.py REPO GROUPS_NPY OUT_JSON
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd

repo, gpath, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
g = np.load(gpath); s = (g == 1) | (g == 3)
box = np.zeros(g.shape, bool); box[140:260, 80:500] = True
R = lambda *p: repo.joinpath('results', *p)
half = lambda f: {k: 0.5 * (np.load(str(f) % 0)[k] + np.load(str(f) % 1)[k]) for k in np.load(str(f) % 0).files}
mp = np.load(R('ecro_lr3_114c', 'analysis', 'wl114c_maps.npz'))
oF = half(R('ecro_lr3_114c', 'eval', 'oracle_F_spp512_h%d.npz'))
oD6 = half(R('ecro_lr3_114a', 'primary', 'eval', 'oracle_D6_spp512_h%d.npz'))
dp = half(R('ecro_lr3_114a', 'qual', 'deep96_h%d.npz'))
a2 = np.load(R('ecro_lr3_114a', 'qual', 'a2_halves.npz'))
deep_ge3 = sum(dp[k] for k in ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96') if k in dp)
comp = {
    'ref65_total': mp['ref65_gi'], 'deep96_total': mp['phys_deep96_local'], 'learned_VDEN_F_10202_total': mp['VDEN_F_10202'],
    'oracle_F_total': mp['oracle_F'],
    'deep96_e2': dp['e2'], 'deep96_events_ge3': deep_ge3,
    'tableF_e2': oF['e2'], 'tableF_hl': oF['hl'],
    'tableD6_e2': oD6['e2'], 'tableD6_hl': oD6['hl'],
    'pointwiseD6_e2': 0.5 * (a2['e2_0'] + a2['e2_1']), 'pointwiseD6_h_events3to6': 0.5 * (a2['h_0'] + a2['h_1']),
}
def table(gr, comp):
    s_ = (gr == 1) | (gr == 3); r = {}
    for nm, code in (('vertical_gap', 1), ('seat_crease', 3)):
        seg = gr == code
        dd = nd.distance_transform_edt(~seg); ring = (dd >= 4) & (dd <= 10) & ~s_ & box
        r[nm] = {'n_crease': int(seg.sum()), 'n_ring': int(ring.sum())}
        for k, a in comp.items():
            a = a.mean(-1) if a.ndim == 3 else a
            r[nm][k] = {'crease': float(a[seg].mean()), 'ring': float(a[ring].mean()), 'ratio': float(a[seg].mean() / a[ring].mean())}
    return r


res = {'in_sample': table(g, comp)}
ref = mp['ref65_gi'].mean(-1)
hF = [np.load(R('ecro_lr3_114c', 'eval', f'oracle_F_spp512_h{i}.npz')) for i in (0, 1)]
hD = [np.load(R('ecro_lr3_114a', 'primary', 'eval', f'oracle_D6_spp512_h{i}.npz')) for i in (0, 1)]
for sel in (0, 1):
    ev = 1 - sel
    r = (hF[sel]['e2'] + hF[sel]['hl']).mean(-1) - ref
    s1 = (r < np.percentile(r, 0.5)) & box
    ys, xs = np.nonzero(s1); gr = np.zeros(g.shape, np.int8); gr[ys, xs] = np.where(ys < 225, 1, 3)
    c = dict(comp)
    c.update({'tableF_e2': hF[ev]['e2'], 'tableF_hl': hF[ev]['hl'], 'tableD6_e2': hD[ev]['e2'], 'tableD6_hl': hD[ev]['hl'],
              'oracle_F_total': hF[ev]['e2'] + hF[ev]['hl'], 'tableF_e2_selection_half': hF[sel]['e2']})
    c.pop('learned_VDEN_F_10202_total')          # its readout shares the seeds of both halves
    res[f'split_half_s{sel}'] = table(gr, c)
json.dump(res, open(out, 'w'), indent=1)
for part, rr in res.items():
    print('==', part)
    for nm, d in rr.items():
        print(nm, d['n_crease'], d['n_ring'])
        for k, v in d.items():
            if isinstance(v, dict):
                print(f'   {k:28s} crease {v["crease"]:.4f} ring {v["ring"]:.4f} ratio {v["ratio"]:.3f}')
