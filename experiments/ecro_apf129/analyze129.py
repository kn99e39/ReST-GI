"""WL129 analysis: paired bootstrap of Module E, Module F camera outcomes, contracts, Module G / H checks and the APF-H1 / H2 / H3
verdicts by the frozen protocol mapping.

  python analyze129.py RESULTS_ROOT [--cases ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = json.loads((HERE / 'protocol' / 'apf129.json').read_text())
ACC = PROTO['acceptance']
TOL = ACC['tolerances']


def load(p):
    return json.loads(Path(p).read_text())


def boot_ratio(num_a, num_b, n, seed, B):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n))
    ra = num_a[idx].sum(1); rb = num_b[idx].sum(1)
    return np.quantile(ra / rb, [0.025, 0.975])


def boot_diff(a, b, den, n, seed, B):
    """CI of (sum a - sum b) / sum den over resampled queries."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (B, n))
    d = (a[idx].sum(1) - b[idx].sum(1)) / den[idx].sum(1)
    return np.quantile(d, [0.025, 0.975])


def moduleE_case(root, case, tag='T0'):
    z = np.load(root / 'E' / f'E_{case}_{tag}.npz')
    rep = load(root / 'E' / f'E_{case}_{tag}.json')
    bs = PROTO['moduleE']['bootstrap']
    out = {'summary': rep['summary'], 'fields': {}}
    for f in rep['fields']:
        ref = z[f'{f}__ref_q']; n = len(ref)
        a = z[f'{f}__A1__total_q']; b = z[f'{f}__B1__total_q']
        r = float(a.sum() / b.sum())
        lo, hi = boot_ratio(a, b, n, bs['seed'], bs['resamples'])
        row = {'ratio_A1_B1': r, 'ci': [float(lo), float(hi)]}
        if r <= 0.95 and hi < 1:
            row['outcome'] = 'IMPROVE'
        elif r >= 1.05 and lo > 1:
            row['outcome'] = 'DEGRADE'
        else:
            row['outcome'] = 'EQUIVALENT'
        for k in PROTO['R_control']['kinds']:
            rk = z[f'{f}__R_{k}__total_q']
            row[f'ratio_R_{k}_B1'] = float(rk.sum() / b.sum())
        # H3 (gain_A1 - gain_R = L1(R) - L1(A1)); gain_A1 = L1(B1) - L1(A1)
        rsa = z[f'{f}__R_SA__total_q']
        row['gain_A1'] = float((b.sum() - a.sum()) / ref.sum())
        row['gain_A1_ci'] = [float(x) for x in boot_diff(b, a, ref, n, bs['seed'] + 1, bs['resamples'])]
        row['gain_R_SA'] = float((b.sum() - rsa.sum()) / ref.sum())
        row['gainA1_minus_gainR_ci'] = [float(x) for x in boot_diff(rsa, a, ref, n, bs['seed'] + 2, bs['resamples'])]
        out['fields'][f] = row
    return out


def moduleF(root):
    p = root / 'F' / 'F_bmw.json'
    if not p.exists():
        return None
    rep = load(p)
    out = {'authentication': {}, 'cameras': {}}
    b1 = rep['arms']['B1']; a1 = rep['arms'].get('A1')
    out['authentication'] = {'tables_equal_WL118KS': [t.get('equals_WL118KS') for t in b1['tables']],
                             'readouts_equal_WL118KS': {v: c['readout_equals_WL118KS'] for v, c in b1['cameras'].items()}}
    if a1 is None:
        return out
    n_imp = n_deg = 0
    for v in b1['cameras']:
        sb = b1['cameras'][v]['regions']['full']; sa = a1['cameras'][v]['regions']['full']
        row = {}
        for sc in ('1', '4', '16'):
            B, A = sb[sc], sa[sc]
            d = A['relative_l1'] - B['relative_l1']
            s = B['reference_se'] + A['table_se'] + A['readout_se'] + B['table_se'] + B['readout_se']
            o = 'IMPROVE' if d < -2 * s else 'DEGRADE' if d > 2 * s else 'EQUIVALENT'
            row[sc] = dict(B1=B['relative_l1'], A1=A['relative_l1'], d=d, s=s, outcome=o,
                           B1_bias=B['signed_bias'], A1_bias=A['signed_bias'])
        out['cameras'][v] = row
        n_imp += row['4']['outcome'] == 'IMPROVE'; n_deg += row['4']['outcome'] == 'DEGRADE'
    out['n_improve_scale4'] = n_imp; out['n_degrade_scale4'] = n_deg
    return out


def moduleG(root, cases):
    out = {}
    ok_all = True
    for case in cases:
        p = root / 'G' / f'G_{case}.json'
        if not p.exists():
            out[case] = None; ok_all = False
            continue
        rep = load(p)
        fails = []
        for ed in rep['edits']:
            for st in ed['steps']:
                for arm in ('B1', 'A1'):
                    a = st[arm]
                    chk = {'posed_plane': a['posed_plane_dist_max_m'] <= TOL['posed_plane_dist_max_m'],
                           'posed_bary': a['posed_bary_excess_max'] <= TOL['posed_bary_excess_max'],
                           'frame': a['frame_transport_err_max'] <= TOL['frame_transport_err_max'],
                           'area': a['area_identical'],
                           'lookup': a['lookup']['agree'] >= TOL['gpu_lookup_agree_min'],
                           'coverage': a['relation']['coverage'] >= TOL['invalidation_coverage']}
                    if 'return_to_T0' in a:
                        chk['return'] = a['return_to_T0']['hit_equal'] and a['return_to_T0']['bin_equal']
                    bad = [k for k, v in chk.items() if not v]
                    if bad:
                        fails.append(dict(edit=ed['id'], step=st['step'], arm=arm, failed=bad))
        out[case] = {'failures': fails}
        ok_all &= not fails
    out['all_pass'] = bool(ok_all)
    return out


def moduleH(root):
    p = root / 'H' / 'H.json'
    if not p.exists():
        return None
    rep = load(p)
    out = {}
    c3 = True
    for kind, rows in rep.items():
        ious = [r['A1_iou'] for r in rows]
        out[kind] = {'A1_iou_min': float(min(ious)), 'A1_iou_median': float(np.median(ious)),
                     'B1_iou_min': float(min(r['B1_iou'] for r in rows))}
        if kind in ('plane', 'boundary'):
            c3 &= min(ious) >= 0.80
    out['C3_pass'] = bool(c3)
    return out


def contracts(root, cases):
    out = {}
    ok = True
    for case in cases:
        p = root / 'contracts' / f'contracts_{case}.json'
        if not p.exists():
            out[case] = None; ok = False
            continue
        r = load(p)
        c = dict(A1_C1=r['A1']['C1_pass'], A1_C4=r['A1']['C4_pass'], C5=r['C5_pass'], A1_cone=r['A1']['cone_pass'],
                 B1_C1=r['B1']['C1_pass'], refine_coarsen=r['refine_coarsen'])
        out[case] = c
        ok &= c['A1_C1'] and c['A1_C4'] and c['C5'] and c['A1_cone']
    out['A1_contracts_pass'] = bool(ok)
    return out


def main(root, cases):
    root = Path(root)
    res = {'contracts': contracts(root, cases)}
    res['E'] = {c: moduleE_case(root, c) for c in cases if (root / 'E' / f'E_{c}_T0.npz').exists()}
    res['F'] = moduleF(root)
    res['G'] = moduleG(root, cases)
    res['H'] = moduleH(root)
    pf = PROTO['moduleE']['primary_field']
    oc = {c: res['E'][c]['fields'][pf]['outcome'] for c in res['E']}
    # APF-H1
    if not res['contracts']['A1_contracts_pass']:
        h1 = 'CONTRACT_FAILED'
    else:
        full = [oc.get('bmw'), oc.get('lr3')]
        syn = [oc.get(c) for c in ('H1', 'H2', 'H3')]
        F = res['F'] or {}
        fi, fd = F.get('n_improve_scale4', 0), F.get('n_degrade_scale4', 0)
        c3 = (res['H'] or {}).get('C3_pass', False)
        sup = (all(x == 'IMPROVE' for x in full) and sum(x == 'IMPROVE' for x in syn) >= 2 and 'DEGRADE' not in oc.values()
               and fi >= 2 and fd == 0)
        if sup and c3:
            h1 = 'SUPPORTED'
        elif 'DEGRADE' in full or (not any(x == 'IMPROVE' for x in full) and fi < 2):
            h1 = 'NOT_SUPPORTED'
        else:
            h1 = 'INCONCLUSIVE'
    # APF-H2
    h2 = 'SUPPORTED' if res['G']['all_pass'] else 'CONTRACT_FAILED'
    # APF-H3
    def h3_case(c):
        r = res['E'][c]['fields'][pf]
        lo, hi = r['gain_A1_ci']; dlo, dhi = r['gainA1_minus_gainR_ci']
        return dict(a1_pos=lo > 0, diff_pos=dlo > 0, diff_neg=dhi < 0)
    hc = [h3_case(c) for c in ('bmw', 'lr3') if c in res['E']]
    if len(hc) == 2 and all(x['a1_pos'] and x['diff_pos'] for x in hc):
        h3 = 'SUPPORTED'
    elif len(hc) == 2 and all(x['diff_neg'] for x in hc):
        h3 = 'NOT_SUPPORTED'
    else:
        h3 = 'INCONCLUSIVE'
    res['verdicts'] = {'APF_H1': h1, 'APF_H2': h2, 'APF_H3': h3, 'moduleE_primary_outcomes': oc}
    (root / 'analysis').mkdir(exist_ok=True)
    (root / 'analysis' / 'analysis.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['verdicts'], indent=1))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('--cases', nargs='+', default=PROTO['moduleE']['cases'])
    a = ap.parse_args()
    main(a.root, a.cases)
