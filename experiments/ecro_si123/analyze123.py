"""WL123 Stage A analysis (CPU): source-information attribution on the camera's HIGH and complete image.
  python analyze123.py ROOT PLAN.json  -> ROOT/A/stageA.json

Metric (WL119B Stage D, analyzeD_b unchanged and imported): the debiased block metric of two independent camera seeds (each with its own
probe stream and its own incident-table replica), eps = sqrt(sum w (X1 - H1)(X2 - H2) / sum w H1 H2) on the 8 x 8 blocks entirely inside
the ROI, launch-jackknife SE (masked-pixel block bootstrap below 20 full blocks or 2 launches per seed); parts (lights) pooled as separate
jackknife groups; paired differences of two contrasts on the same paths with the paired launch jackknife (analyzeD_b.metric_diff).

Probe variants (jobs123.variants): class c2 (object outer surface) and c1 (stationary rectangles), output pt (exact point / direction) or
ec (the ECRO output cell: SA level 1 m 1 / S1 25 cm), input X (exact incident field) or an incident-table encoding (c1 / s1 / c16 / s16).
The reference of every contrast is the exact probe pt.X. Estimands:
  c2    the object-surface HIGH component: X = c2_<o>_<i>, H = c2_pt_X
  c1    the stationary-material HIGH component: X = c1_<o>_<i>, H = c1_pt_X
  high  HIGH (c1 + c2): X = c1_<o>_<i> + c2_<o>_<i>, H = c1_pt_X + c2_pt_X (opaque object: c1 only)
  img   complete image: X = camera total + (c1_<o>_<i> - c1_pt_X) + (c2_<o>_<i> - c2_pt_X), H = camera total
Quantities per (ROI, estimand): e_out = eps(ec.X) (output loss with the exact input), e_in[i] = eps(pt.i) (input loss with the exact
output), e_comb[i] = eps(ec.i) (combined), pot = e_comb[c1] - e_out (what an exact source would remove under the existing output; paired),
gain[i] = e_comb[c1] - e_comb[i] (what the oracle encoding i buys under the existing output; paired)."""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import analyzeD_b as AD  # noqa: E402

ENCS = ('c1', 's1', 'c16', 's16')
STATE_X = {'c1': 1, 's1': 16, 'c16': 16, 's16': 256}         # incident-state size relative to the ECRO encoding (cells x bins)
GATED = [('S', 'ZC', 'floor_caustic'), ('S', 'V0', 'receiver_minus_caustic'), ('L', 'VTLL', 'through_focal'), ('L', 'V0', 'receiver')]
CONTROL = [('O', 'V0', 'floor_near'), ('O', 'V0', 'receiver')]
DESCR = [('S', 'ZC', 'receiver'), ('S', 'V0', 'floor_caustic'), ('L', 'VTLL', 'object'), ('L', 'V0', 'focal'), ('L', 'VTLL', 'annulus')]
RULES = {
    'material_pot': 'pot = e_comb[c1] - e_out on the HIGH estimand: ci95 lower bound > 0.02 and pot >= 0.25 e_comb[c1]; and the complete-image '
                    'pot ci95 lower bound > 0',
    'material_gain': 'gain[i] = e_comb[c1] - e_comb[i] on the HIGH estimand with ci95 lower bound > 0.02, for an oracle encoding i with state '
                     '<= 16x the ECRO encoding (s1, c16)',
    'outcome': 'NOT_EVALUABLE iff the v_pt contract fails or a gated ROI is missing; else PROCEED_B iff some gated ROI has a material pot and '
               'a material gain of a <= 16x encoding; STOP_COST iff some gated ROI has a material pot but none has a material <= 16x gain; '
               'STOP_OUTPUT_DOMINANT iff no gated ROI has a material pot and e_out (HIGH) is INADEQUATE (eps - 2 SE > 0.05) on >= 1 gated '
               'ROI; else STOP_NO_SOURCE_LOSS',
    'contract': 'per gated workload view: the exact probes c1_pt_X + c2_pt_X vs the camera R1 HIGH of address classes 1 + 2 on the gated '
                'ROI: |signed_sq| <= max(2.73 SE, 0.01^2) and |energy ratio - 1| <= 0.005 + 2.73 SE (WL119B v_pt contract form)',
    'tol': AD.TOL, 'se_max_adequate': AD.SE_MAX}


def load(root, wl, view):
    fs = [Path(root) / 'A' / f'pr_{wl}_{view}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    cfg = json.loads(str(zs[0]['cfg']))
    th = zs[0]['through'] if np.isfinite(zs[0]['through']).any() else None
    R = CB.rois(zs[0]['cls'], zs[0]['P'], cfg, th)
    if 'receiver' in R and 'floor_caustic' in R:
        R['receiver_minus_caustic'] = R['receiver'] & ~R['floor_caustic']
    names = [str(x) for x in zs[0]['probe_names']]
    sp = [float(z['spp']) for z in zs]
    keep = [int(x) for x in zs[0]['dec_keep']]; lbk = [int(x) for x in zs[0]['launch_blk_buckets']]
    V = {'rois': R, 'names': names, 'cfg': cfg,
         'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
         'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1)) for i, n in enumerate(names)}
                 for z in zs],
         'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
         'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
         'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs], 'n_reads': zs[0]['n_reads'].tolist(),
         'time': [float(z['s']) for z in zs]}
    return V


B_TOTAL, B_C1, B_C2 = 0, 2 + 6 * 6 + 3, 2 + 6 * 6 + 4          # tracer_b.B_TOTAL, B_ADDR + R1 * 3 + (class - 1)


def _sum(V, k, kind, names):
    d = V['img' if kind == 'i' else 'blk'][k]
    return sum(d[n] for n in names if n in d)


def has_c2(V):
    return 'c2_pt_X' in V['names']


def comb(V, k, kind, est, o, i):
    """(X, H) of seed k, images (kind 'i') or per-launch block sums (kind 'b'), of estimand est for output o and input i."""
    cl = (['c1', 'c2'] if has_c2(V) else ['c1']) if est in ('high', 'img') else [est]
    var = [f'{c}_{o}_{i}' for c in cl]; ref = [f'{c}_pt_X' for c in cl]
    x = _sum(V, k, kind, var); h = _sum(V, k, kind, ref)
    if est == 'img':
        tot = V['cam'][k][B_TOTAL] if kind == 'i' else V['camblk'][k][B_TOTAL]
        return tot + x - h, tot
    return x, h


def parts(Vs, roi, est, o, i):
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        xi, hi = zip(*[comb(V, k, 'i', est, o, i) for k in (0, 1)])
        xb, hb = zip(*[comb(V, k, 'b', est, o, i) for k in (0, 1)])
        lp.append(AD.lpart(m, list(xb), list(hb))); ip.append(AD.ipart(m, list(xi), list(hi)))
    return lp, ip


def fin(x):
    if isinstance(x, dict):
        return {k: fin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [fin(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def row(r):
    keys = ('eps', 'se', 'verdict', 'se_kind', 'blocks', 'n_launch', 'signed_sq', 'energy_ratio')
    return {k: r.get(k) for k in keys if k in r}


def diff(Vs, roi, est, a, b):
    la, ia = parts(Vs, roi, est, *a); lb, ib = parts(Vs, roi, est, *b)
    if not la:
        return None
    r = AD.metric_diff(la, ia, lb, ib)
    return {k: r.get(k) for k in ('delta', 'se', 'ci95', 'se_kind')}


def roi_block(Vs, roi):
    out = {'n_parts': sum(1 for V in Vs if V['rois'].get(roi) is not None and V['rois'][roi].sum() >= 64)}
    if out['n_parts'] == 0:
        return None
    ests = ('c2', 'c1', 'high', 'img') if has_c2(Vs[0]) else ('c1', 'high', 'img')
    for est in ests:
        e = {}
        lp, ip = parts(Vs, roi, est, 'ec', 'X'); e['e_out'] = row(AD.judge(AD.metric(lp, ip)))
        for i in ENCS:
            lp, ip = parts(Vs, roi, est, 'pt', i); e[f'e_in_{i}'] = row(AD.judge(AD.metric(lp, ip)))
            lp, ip = parts(Vs, roi, est, 'ec', i); e[f'e_comb_{i}'] = row(AD.judge(AD.metric(lp, ip)))
        e['pot'] = diff(Vs, roi, est, ('ec', 'c1'), ('ec', 'X'))
        for i in ENCS[1:]:
            e[f'gain_{i}'] = diff(Vs, roi, est, ('ec', 'c1'), ('ec', i))
        e['in_vs_out'] = diff(Vs, roi, est, ('pt', 'c1'), ('ec', 'X'))
        out[est] = e
    return out


def contract(Vs, roi):
    """Exact probes (c1 + c2 pt.X) vs the camera's R1 HIGH of classes 1 + 2 on the ROI (pooled over parts)."""
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        x = [_sum(V, k, 'i', ['c1_pt_X', 'c2_pt_X']) for k in (0, 1)]; h = [V['cam'][k][B_C1] + V['cam'][k][B_C2] for k in (0, 1)]
        xb = [_sum(V, k, 'b', ['c1_pt_X', 'c2_pt_X']) for k in (0, 1)]; hb = [V['camblk'][k][B_C1] + V['camblk'][k][B_C2] for k in (0, 1)]
        lp.append(AD.lpart(m, xb, hb)); ip.append(AD.ipart(m, x, h))
    if not lp:
        return None
    r = AD.metric(lp, ip)
    ts = max(AD.Z_FW * r['signed_sq_se'], AD.SSQ_FLOOR) if np.isfinite(r.get('signed_sq_se', np.nan)) else float('nan')
    ok_s = bool(abs(r['signed_sq']) <= ts); ok_e = bool(abs(r['energy_ratio'] - 1) <= AD.CONTRACT['energy_abs'] + AD.Z_FW * r['energy_se'])
    return {'signed_sq': r['signed_sq'], 'signed_sq_bound': ts, 'energy_ratio': r['energy_ratio'], 'energy_se': r['energy_se'],
            'ok_signed_sq': ok_s, 'ok_energy': ok_e, 'ok': ok_s and ok_e}


def material_pot(b):
    h, im = b['high'], b['img']
    p = h.get('pot'); pi = im.get('pot'); ec = h['e_comb_c1']['eps']
    if not p or not pi or p['ci95'] is None or ec is None:
        return None
    return bool(p['ci95'][0] > 0.02 and p['delta'] >= 0.25 * ec and pi['ci95'][0] > 0)


def material_gain(b):
    return {i: bool(b['high'][f'gain_{i}'] and b['high'][f'gain_{i}']['ci95'][0] > 0.02) for i in ('s1', 'c16')}


def main(root, plan):
    P = json.loads(Path(plan).read_text())
    data = {}
    for wl, views in P['workloads'].items():
        for view in views:
            data[(wl, view)] = load(root, wl, view)
    groups = {}
    for fam, wls in P['families'].items():
        for view in {v for wl in wls for v in P['workloads'][wl]}:
            Vs = [data[(wl, view)] for wl in wls if data.get((wl, view)) is not None]
            groups[(fam, view)] = Vs
    res = {'rules': RULES, 'plan': P, 'rois': {}, 'contract': {}, 'missing': []}
    for fam, view, roi in GATED + CONTROL + DESCR:
        Vs = groups.get((fam, view), [])
        key = f'{fam}_{view}:{roi}'
        b = roi_block(Vs, roi) if Vs else None
        if b is None:
            res['missing'].append(key)
            continue
        if (fam, view, roi) in GATED:
            b['material_pot'] = material_pot(b); b['material_gain'] = material_gain(b)
            res['contract'][key] = contract(Vs, roi)
        res['rois'][key] = b
    gk = [f'{f}_{v}:{r}' for f, v, r in GATED]
    miss = [k for k in gk if k not in res['rois']]
    cok = all(res['contract'].get(k) and res['contract'][k]['ok'] for k in gk if k in res['rois'])
    if miss or not cok:
        out = 'NOT_EVALUABLE'
    else:
        pots = {k: res['rois'][k]['material_pot'] for k in gk}
        gains = {k: any(res['rois'][k]['material_gain'].values()) for k in gk}
        if any(pots[k] and gains[k] for k in gk):
            out = 'PROCEED_B'
        elif any(pots.values()):
            out = 'STOP_COST'
        elif any(res['rois'][k]['high']['e_out']['eps'] is not None and res['rois'][k]['high']['e_out']['se'] is not None
                 and res['rois'][k]['high']['e_out']['eps'] - 2 * res['rois'][k]['high']['e_out']['se'] > AD.TOL for k in gk):
            out = 'STOP_OUTPUT_DOMINANT'
        else:
            out = 'STOP_NO_SOURCE_LOSS'
    res['gated_missing'] = miss; res['contract_ok'] = cok; res['outcome'] = out
    res['timing'] = {f'{wl}_{v}': d['time'] for (wl, v), d in data.items() if d is not None}
    res['exhausted_max'] = max((max(d['exh'][k].values()) for d in data.values() if d is not None for k in (0, 1)), default=None)
    (Path(root) / 'A' / 'stageA.json').write_text(json.dumps(fin(res), indent=1))
    print('outcome', out, 'missing', miss, 'contract_ok', cok)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
