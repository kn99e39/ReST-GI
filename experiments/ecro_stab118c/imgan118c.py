"""WL118C Stage D image analysis (frozen rules I1 / I2 of protocol/stageCD_118c.json), CPU only.

BMW27 (frames118c output dir, six cameras, two halves each):
  reference  ref = mean of halves; LOW = e1 + e2; HIGH = events 3-96 (h + c7_12 + c13_24 + c25_48 + c49_96); GI = e2 + HIGH
  tables     ECRO e1, e2, hl (mean of halves) for 'oracle' and every learned tag; GI = e2 + hl
LR3 (eval114c output dirs): readouts <tag>_spp512_h{0,1} (e2, hl), oracle_F from WL114C's server readouts, reference Ref-65 gi.

Per learned tag (pixels of all cameras pooled; per camera too):
  I1  HIGH learned vs HIGH oracle: |bias_rel| <= 0.10 and rel_l1 <= 0.5
  I2  GI learned vs reference: |bias_rel| <= 0.10 and rel_l1 <= oracle GI rel_l1 + 0.05; representation_limited if the oracle's
      |bias_rel| > 0.10
  LOW check (BMW): ECRO e1 + e2 vs reference e1 + e2 (shared NEE estimator vs path tracing; noise level expected)
Metric definitions: analyze114a.metrics (rel_l1 = sum |x - r| / sum r, bias_rel = mean(x - r) / mean(r), HDR, RGB).

    python imgan118c.py bmw <frames_dir> <out.json> TAG [...]
    python imgan118c.py lr3 <eval_dir> <wl114c_eval_dir> <out.json> TAG [...]
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import analyze114a as A  # noqa: E402

HIGHB = ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96')


def m(x, r):
    o = A.metrics(x, r, np.ones(np.shape(r)[:2], bool))      # mask form: same definitions, no SSIM (pooled pixel arrays)
    return {k: o[k] for k in ('rel_l1', 'bias_rel', 'hdr_rmse', 'ldr_rmse', 'mean_est', 'mean_ref')}


def rules(hl, hl_or, gi, gi_or, gi_ref):
    i1 = m(hl, hl_or); g = m(gi, gi_ref); go = m(gi_or, gi_ref)
    rep_lim = abs(go['bias_rel']) > 0.10
    return {'I1_high_vs_oracle': i1, 'I1': bool(abs(i1['bias_rel']) <= 0.10 and i1['rel_l1'] <= 0.5),
            'GI_vs_reference': g, 'oracle_GI_vs_reference': go,
            'I2': bool(abs(g['bias_rel']) <= 0.10 and g['rel_l1'] <= go['rel_l1'] + 0.05), 'I2_representation_limited': bool(rep_lim)}


def bmw(fdir, outp, *tags):
    fdir = Path(fdir); meta = json.loads((fdir / 'frames_meta.json').read_text()); ncam = len(meta['cameras'])
    ld = lambda p: {k: np.load(p)[k] for k in np.load(p).files if k.startswith(('ref_', 'ecro_'))}
    ref, tab = [], {t: [] for t in ('oracle',) + tags}
    noise = []
    for ci in range(ncam):
        h = [ld(fdir / f'reference_cam{ci:02d}_h{i}.npz') for i in (0, 1)]
        r = {k: 0.5 * (h[0][k] + h[1][k]) for k in h[0]}
        hi = lambda d: sum(d[f'ref_{b}'] for b in HIGHB if f'ref_{b}' in d)
        ref.append({'low': r['ref_e1'] + r['ref_e2'], 'high': hi(r), 'gi': r['ref_e2'] + hi(r), 'e2': r['ref_e2']})
        g0, g1 = h[0]['ref_e2'] + hi(h[0]), h[1]['ref_e2'] + hi(h[1])
        noise.append(float(np.abs(g0 - g1).sum() / 2 / max(float((0.5 * (g0 + g1)).sum()), 1e-30)))
        for t in tab:
            e = [ld(fdir / f'{t}_cam{ci:02d}_h{i}.npz') for i in (0, 1)]
            z = {k: 0.5 * (e[0][k] + e[1][k]) for k in e[0]}
            tab[t].append({'low': z['ecro_e1'] + z['ecro_e2'], 'hl': z['ecro_hl'], 'gi': z['ecro_e2'] + z['ecro_hl']})
    cat = lambda L, k: np.concatenate([x[k].reshape(-1, 3) for x in L])[None]
    res = {'cameras': meta['cameras'], 'reference_GI_halves_rel_l1_over_2': noise, 'oracle': {
        'HIGH_vs_reference_HIGH': m(cat(tab['oracle'], 'hl'), cat(ref, 'high')), 'GI_vs_reference': m(cat(tab['oracle'], 'gi'), cat(ref, 'gi')),
        'LOW_vs_reference_LOW': m(cat(tab['oracle'], 'low'), cat(ref, 'low')),
        'per_camera_GI': [m(tab['oracle'][c]['gi'], ref[c]['gi']) for c in range(ncam)]}, 'tags': {}}
    for t in tags:
        o = rules(cat(tab[t], 'hl'), cat(tab['oracle'], 'hl'), cat(tab[t], 'gi'), cat(tab['oracle'], 'gi'), cat(ref, 'gi'))
        o['per_camera'] = [rules(tab[t][c]['hl'], tab['oracle'][c]['hl'], tab[t][c]['gi'], tab['oracle'][c]['gi'], ref[c]['gi']) for c in range(ncam)]
        o['LOW_vs_reference_LOW'] = m(cat(tab[t], 'low'), cat(ref, 'low'))
        o['HIGH_vs_reference_HIGH'] = m(cat(tab[t], 'hl'), cat(ref, 'high'))
        res['tags'][t] = o
        print(t, 'I1', o['I1'], 'I2', o['I2'], json.dumps({k: round(v, 4) for k, v in o['I1_high_vs_oracle'].items() if k in ('rel_l1', 'bias_rel')}))
    Path(outp).write_text(json.dumps(res, indent=1))


def lr3(edir, wdir, outp, *tags):
    edir, wdir = Path(edir), Path(wdir)
    R65 = np.load(A.REFD / 'static_V0.npz')['gi']
    rd = lambda d, t: [np.load(d / f'{t}_spp512_h{i}.npz') for i in (0, 1)]
    est = lambda hs: (0.5 * (hs[0]['hl'] + hs[1]['hl']), 0.5 * (hs[0]['e2'] + hs[0]['hl'] + hs[1]['e2'] + hs[1]['hl']))
    hl_or, gi_or = est(rd(wdir, 'oracle_F'))
    res = {'oracle_GI_vs_Ref65': m(gi_or, R65), 'tags': {}}
    for t in tags:
        d = edir if (edir / f'{t}_spp512_h0.npz').exists() else wdir
        hl, gi = est(rd(d, t))
        res['tags'][t] = {**rules(hl, hl_or, gi, gi_or, R65), 'readout_dir': str(d)}
        print(t, res['tags'][t]['I1'], res['tags'][t]['I2'], round(res['tags'][t]['I1_high_vs_oracle']['rel_l1'], 4))
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'bmw':
        bmw(*sys.argv[2:])
    else:
        lr3(*sys.argv[2:])
