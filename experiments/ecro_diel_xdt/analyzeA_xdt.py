"""XDT Stage A analysis: reference qualification (protocol stage_A.reference_qualification), point-light completeness (path = NEE-
reachable families vs ptracer = complete), dielectric vs controls on the receiver, rigid-displacement change, and (if present) the
path-family / ownership decomposition shares per ROI under rules R0 / R1.
  python analyzeA_xdt.py RESULTS_ROOT      (RESULTS_ROOT/ref/*.npy, RESULTS_ROOT/A/mask_*.npz, RESULTS_ROOT/A/dec_*.npy)
ROIs (pixel-centre first hit): object (sphere / slab: transmitted background + surface reflection), receiver (floor within 0.45 m of
the object centre in xz: shadow + caustic), background (A: checkerboard not seen through the slab).
"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]); ref = R / 'ref'; A = R / 'A'


def load(fix, var, light, integ, spp, s):
    p = ref / f'{fix}_{var}_{light}_{integ}_spp{spp}_s{s}.npy'
    return np.load(p).astype(np.float64) if p.exists() else None


def rois(fix, var, res):
    mv_ = 'moved' if var == 'moved' else 'diel'; z = np.load(A / f'mask_{fix}_{mv_}_{res}.npz'); cls, p = z['cls'], z['p']
    off = 0.15 if var == 'moved' else 0.0
    out = {'object': cls == 0}
    if fix == 'A':
        out['background'] = cls == 2
        out['receiver'] = (cls == 1) & (np.hypot(p[..., 0] - off, p[..., 2] + 0.3) < 0.45)
    else:
        out['receiver'] = (cls == 1) & (np.hypot(p[..., 0] - off, p[..., 2]) < 0.45)
    return out


def m(img, roi):
    return float(img[roi].mean())


res = {'qualification': {}, 'point_light_completeness': {}, 'controls': {}, 'displacement': {}, 'convergence': {}, 'decomposition': {}}
for fix in ('A', 'B', 'C'):
    for var in ('diel', 'moved', 'opaque', 'match', 'rough'):
        h = [load(fix, var, 'area', 'path', 16384, s) for s in (1, 2)]
        if h[0] is None:
            continue
        rr = rois(fix, var, 512); q = {}
        for k, roi in rr.items():
            if roi.sum() < 50:
                continue
            a, b = m(h[0], roi), m(h[1], roi); mean = (a + b) / 2; sig = abs(a - b) / 2
            e = {'mean': mean, 'half_rel_noise': sig / max(mean, 1e-12), 'pixels': int(roi.sum())}
            if var in ('diel', 'moved') and k != 'object':
                pt = [load(fix, var, 'area', 'ptracer', 16384, s) for s in (1, 2)]
                if pt[0] is not None:
                    pm = (m(pt[0], roi) + m(pt[1], roi)) / 2; ps = abs(m(pt[0], roi) - m(pt[1], roi)) / 2
                    d = abs(mean - pm) / max(mean, 1e-12); tol = 0.03 + 2 * np.hypot(sig, ps) / max(mean, 1e-12)
                    e.update(ptracer_mean=pm, path_vs_ptracer_rel=d, tolerance=tol, ptracer_agrees=bool(d <= tol))
            e['qualified'] = bool(e['half_rel_noise'] <= 0.01 and e.get('ptracer_agrees', True))
            q[k] = e
        res['qualification'][f'{fix}_{var}'] = q
    # convergence ladder (diel, path, seed 11) vs the 2 x 16k mean
    full = (load(fix, 'diel', 'area', 'path', 16384, 1) + load(fix, 'diel', 'area', 'path', 16384, 2)) / 2
    rr = rois(fix, 'diel', 512)
    res['convergence'][fix] = {str(spp): {k: float(np.sqrt(((load(fix, 'diel', 'area', 'path', spp, 11) - full)[roi] ** 2).mean()) / max(m(full, roi), 1e-12))
                                         for k, roi in rr.items() if roi.sum() >= 50} for spp in (256, 1024, 4096)}
    # point light: path (NEE-reachable only) vs ptracer (complete)
    pp = [load(fix, 'diel', 'point', 'path', 4096, s) for s in (1, 2)]; pt = [load(fix, 'diel', 'point', 'ptracer', 16384, s) for s in (1, 2)]
    if pp[0] is not None and pt[0] is not None:
        e = {}
        for k, roi in rr.items():
            if k == 'object' or roi.sum() < 50:
                continue
            a = (m(pp[0], roi) + m(pp[1], roi)) / 2; b = (m(pt[0], roi) + m(pt[1], roi)) / 2
            e[k] = {'path_NEE_reachable': a, 'ptracer_complete': b, 'unreachable_share_of_complete': (b - a) / max(b, 1e-12)}
        res['point_light_completeness'][fix] = e
    # controls on the receiver: diel vs match (index-matched = no refraction) vs opaque
    mm = {v: (load(fix, v, 'area', 'path', 16384, 1) + load(fix, v, 'area', 'path', 16384, 2)) / 2 for v in ('diel', 'match', 'opaque', 'rough')}
    roi = rr['receiver']
    res['controls'][fix] = {v: m(mm[v], roi) for v in mm} | {'diel_minus_match_rel': (m(mm['diel'], roi) - m(mm['match'], roi)) / m(mm['match'], roi),
                                                              'opaque_minus_match_rel': (m(mm['opaque'], roi) - m(mm['match'], roi)) / m(mm['match'], roi)}
    mv = (load(fix, 'moved', 'area', 'path', 16384, 1) + load(fix, 'moved', 'area', 'path', 16384, 2)) / 2
    d = mv - mm['diel']; union = rr['receiver'] | rois(fix, 'moved', 512)['receiver']
    res['displacement'][fix] = {'receiver_union_mean_abs_change_rel': float(np.abs(d[union]).mean() / max(mm['diel'][union].mean(), 1e-12)),
                                'receiver_union_signed_change_rel': float(d[union].mean() / max(mm['diel'][union].mean(), 1e-12))}
# decomposition: buckets rule(2) x family(2: REACH, UNREACH) x event(3: 1, 2, 3+) + DIRECT_LIGHT
for p in sorted(A.glob('dec_*.npy')):
    _, fix, var, light, sppt, st = p.stem.split('_')
    img = np.load(p).astype(np.float64)                      # (256, 256, 13, 3)
    rr = rois(fix, var, 256); e = {}
    for k, roi in rr.items():
        if roi.sum() < 20:
            continue
        v = img[roi].sum(-1).mean(0)                         # mean over ROI pixels, RGB summed, per bucket
        tot = v[0:6].sum()
        sh = lambda a: float(a / max(tot, 1e-30))
        e[k] = {'total_rgbsum': float(tot), 'direct_light_rgbsum': float(v[12]),
                'unreachable_share': sh(v[3:6].sum()),
                'R0': {'LOW_reach': sh(v[0] + v[1]), 'HIGH_reach': sh(v[2]), 'LOW_unreach': sh(v[3] + v[4]), 'HIGH_unreach': sh(v[5])},
                'R1': {'LOW_reach': sh(v[6] + v[7]), 'HIGH_reach': sh(v[8]), 'LOW_unreach': sh(v[9] + v[10]), 'HIGH_unreach': sh(v[11])},
                'rule_consistency': float(abs(v[6:12].sum() - tot) / max(tot, 1e-30))}
    ref_mean = None
    rp = [load(fix, var, light, 'path', 16384 if light == 'area' else 4096, s) for s in (1, 2)]
    res['decomposition'][p.stem] = e
json.dump(res, open(R / 'stageA_metrics.json', 'w'), indent=1)
print(json.dumps({'qualification': {k: {kk: [round(vv['half_rel_noise'], 4), vv.get('ptracer_agrees'), vv['qualified']] for kk, vv in v.items()} for k, v in res['qualification'].items()},
                  'point_light_completeness': res['point_light_completeness'], 'controls': res['controls'], 'displacement': res['displacement']}, indent=1))
