"""WL132 Amendment 4, Phase B verdict (numpy only). Implements the rules frozen in experiments/ecro_int132/protocol/amendment4_132.json
literally; nothing here is tuned after the Phase B evidence exists.

Inputs
  --b6     a4_b6_analyze.py output over the Phase B launches (arms H, I, HD, ID)
  --v2-sc  a4_v2.py ztest output on the confirmation sidecars (bias 0)
  --v2-inj a4_v2.py ztest output on the same sidecars with --bias 0.01 (sensitivity control)
  --v2-nat a4_v2.py native output on the same confirmation items
  --out    verdict JSON

Rules (copied from amendment4_132.json; see there for the justification):
  B6  per (view, table): E = 4 * max(E_HH, 1e-9), E_HH = max |d| over the fresh H-launch pairs.
      C0 control validity   max |S - H_k| <= E for every table          (fails -> INCONCLUSIVE)
      C1 historical artifact max |S - I_j| <= E for every table
      C2 fresh historical    max |H_k - I_j| <= E for every table
      D  deterministic diagnostic: every table bitwise within HD-HD and within ID-ID is bitwise HD-ID (>= 1 such table)
      SUPPORTED iff C0, C1, C2 hold on every table;
      CONDITIONALLY_SUPPORTED iff C0 holds, C1 / C2 fail only on tables with max(|S-I|, |H-I|) <= 4 * max(E_HH, E_II, 1e-9), and D holds;
      NOT_SUPPORTED otherwise (classification REAL_IMPLEMENTATION_REGRESSION if D fails, else INCONCLUSIVE).
  V2  recovered statistic (pooled SD of the literal group z), interval [0.9, 1.1] (unchanged from the frozen V2).
      R1 sidecar pooled SD in [0.9, 1.1]; R2 native control pooled SD in [0.9, 1.1];
      R3 per-item paired mean-z difference D_i = mean_z_sc(i) - mean_z_nat(i): |mean D| <= 3 SE(D) (SE = SD_items / sqrt(n_items));
      P  power: minimum detectable multiplicative bias MDB = 3 SE(D) / s <= 0.01, s = (mean_z_inj - mean_z_sc) / 0.01 (pooled).
      R2 fails -> INCONCLUSIVE; R1 fails (R2 holds) -> NOT_SUPPORTED (ESTIMATOR_OR_TARGET_DEFECT);
      R1, R2 hold and R3 fails -> NOT_SUPPORTED (ESTIMATOR_OR_TARGET_DEFECT); R1-R3 and P hold -> SUPPORTED (MEASUREMENT_WIRING_DEFECT);
      R1-R3 hold and P fails -> CONDITIONALLY_SUPPORTED (bias at the 1 % level not resolvable).
  DOWNSTREAM  per affected evidence item, from the A4-B6 / A4-V2 outcome (see the protocol mapping).

  python a4_verdict132.py --b6 B.json --v2-sc SC.json --v2-inj INJ.json --v2-nat NAT.json --out OUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

FLOOR = 1e-9
FACTOR = 4.0
V2_LO, V2_HI = 0.9, 1.1
BIAS_INJ = 0.01
MDB_MAX = 0.01
S, C, N, I = 'SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE'


def g(row, key, field='maxabs_max'):
    return row['groups'][key][field] if key in row['groups'] else None


def b6(path):
    r = json.loads(Path(path).read_text(encoding='utf-8'))
    arms = sorted({l['arm'] for l in r['launches']})
    need = {'H', 'I', 'HD', 'ID'}
    if not need <= set(arms):
        return {'verdict': I, 'reason': f'missing arms {sorted(need - set(arms))}', 'classification': ['INCONCLUSIVE']}
    n_h = sum(l['arm'] == 'H' for l in r['launches'])
    rows, fail0, fail12, beyond_pooled = [], [], [], []
    det_tables, det_diff = 0, []
    rerun_zero_cross_nonzero, hh_nonzero = 0, 0
    for v, vd in r['views'].items():
        for k, row in vd['tables'].items():
            ehh = g(row, 'H-H') or 0.0
            eii = g(row, 'I-I') or 0.0
            E = FACTOR * max(ehh, FLOOR)
            Epool = FACTOR * max(ehh, eii, FLOOR)
            sh, si, hi = g(row, 'S-H'), g(row, 'S-I'), g(row, 'H-I')
            c0 = sh <= E
            c1 = si <= E
            c2 = hi <= E
            rec = {'view': v, 'table': k, 'E_HH': ehh, 'E_II': eii, 'E': E, 'S-H': sh, 'S-I': si, 'H-I': hi,
                   'C0': c0, 'C1': c1, 'C2': c2, 'ratio_SI_over_E': si / E, 'ratio_HI_over_E': hi / E,
                   'rerun_inprocess': row.get('inprocess_rerun_maxabs_max')}
            if not c0:
                fail0.append((v, k))
            if not (c1 and c2):
                fail12.append((v, k))
                if max(si, hi) > Epool:
                    beyond_pooled.append((v, k))
            hdhd = g(row, 'HD-HD', 'bitwise_all'); idid = g(row, 'ID-ID', 'bitwise_all'); hdid = g(row, 'HD-ID', 'bitwise_all')
            if hdhd and idid:
                det_tables += 1
                if not hdid:
                    det_diff.append((v, k))
            rec.update(det_HDHD_bitwise=hdhd, det_IDID_bitwise=idid, det_HDID_bitwise=hdid)
            if (rec['rerun_inprocess'] == 0.0) and eii > 0:
                rerun_zero_cross_nonzero += 1
            if ehh > 0:
                hh_nonzero += 1
            rows.append(rec)
    D = det_tables >= 1 and not det_diff
    if fail0:
        verdict, cls = I, ['INCONCLUSIVE']
    elif not fail12:
        verdict, cls = S, []
    elif not beyond_pooled and D:
        verdict, cls = C, []
    else:
        verdict, cls = N, (['REAL_IMPLEMENTATION_REGRESSION'] if not D else ['INCONCLUSIVE'])
    if verdict in (S, C):
        if rerun_zero_cross_nonzero > 0:
            cls.append('INVALID_QUALIFICATION_METHOD')
        if hh_nonzero > 0:
            cls.append('NUMERICAL_REPRODUCIBILITY_LIMITATION')
    return {'verdict': verdict, 'classification': cls, 'n_tables': len(rows), 'n_H_launches': n_h,
            'C0_failures': fail0, 'C1_or_C2_failures': fail12, 'failures_beyond_pooled_envelope': beyond_pooled,
            'D': {'holds': D, 'tables_bitwise_in_both_det_arms': det_tables, 'tables_differing_HD_ID': det_diff},
            'tables_inprocess_rerun_exact_but_II_differs': rerun_zero_cross_nonzero, 'tables_HH_nonzero': hh_nonzero,
            'max_ratio_SI_over_E': max(x['ratio_SI_over_E'] for x in rows), 'max_ratio_HI_over_E': max(x['ratio_HI_over_E'] for x in rows),
            'rows': rows}


def item_key(p):
    p = Path(str(p).replace('\\', '/'))
    stem = p.stem.split('_')[0]
    return f'{p.parent.name}/{stem}'


def v2(sc_path, inj_path, nat_path):
    sc = json.loads(Path(sc_path).read_text(encoding='utf-8'))
    inj = json.loads(Path(inj_path).read_text(encoding='utf-8'))
    nat = json.loads(Path(nat_path).read_text(encoding='utf-8'))
    msc = {item_key(v['item']): v['summary'] for v in sc['items'].values()}
    minj = {item_key(v['item']): v['summary'] for v in inj['items'].values()}
    mnat = {item_key(k): v['summary'] for k, v in nat['items'].items()}
    common = sorted(set(msc) & set(mnat) & set(minj))
    missing = sorted((set(msc) | set(mnat)) - set(common))
    sd_sc, sd_nat = sc['pooled']['sd'], nat['pooled']['sd']
    r1 = V2_LO <= sd_sc <= V2_HI
    r2 = V2_LO <= sd_nat <= V2_HI
    Dm = np.array([msc[k]['mean'] - mnat[k]['mean'] for k in common])
    se = float(Dm.std(ddof=1) / np.sqrt(len(Dm))) if len(Dm) > 1 else float('inf')
    r3 = abs(float(Dm.mean())) <= 3 * se
    s = (inj['pooled']['mean'] - sc['pooled']['mean']) / BIAS_INJ
    mdb = 3 * se / abs(s) if s != 0 else float('inf')
    p = mdb <= MDB_MAX
    # reported (not gating): SD difference sidecar - native with an item bootstrap (pooled SD recomputed from per-item moments)
    rng = np.random.default_rng(13240)
    def pooled_sd(keys, M):
        n = np.array([M[k]['n'] for k in keys], float); mu = np.array([M[k]['mean'] for k in keys]); sd = np.array([M[k]['sd'] for k in keys])
        m = (n * mu).sum() / n.sum()
        return float(np.sqrt((n * (sd ** 2 + mu ** 2)).sum() / n.sum() - m ** 2))
    bs = []
    keys = np.array(common)
    for _ in range(2000):
        kk = keys[rng.integers(0, len(keys), len(keys))]
        bs.append(pooled_sd(kk, msc) - pooled_sd(kk, mnat))
    if missing:
        verdict, cls = I, ['INCONCLUSIVE']
    elif not r2:
        verdict, cls = I, ['INCONCLUSIVE']
    elif not r1 or not r3:
        verdict, cls = N, ['ESTIMATOR_OR_TARGET_DEFECT']
    elif p:
        verdict, cls = S, ['MEASUREMENT_WIRING_DEFECT']
    else:
        verdict, cls = C, ['MEASUREMENT_WIRING_DEFECT']
    return {'verdict': verdict, 'classification': cls, 'n_items': len(common), 'items_missing_in_an_arm': missing,
            'R1_sidecar_pooled_sd': sd_sc, 'R1': r1, 'R2_native_pooled_sd': sd_nat, 'R2': r2,
            'R3_mean_D': float(Dm.mean()), 'R3_se': se, 'R3': r3,
            'P_sensitivity_dmeanz_per_unit_bias': s, 'P_mdb': mdb, 'P': p,
            'reported': {'sidecar_pooled': sc['pooled'], 'native_pooled': nat['pooled'], 'injected_pooled': inj['pooled'],
                         'sd_diff_sidecar_minus_native': sd_sc - sd_nat,
                         'sd_diff_item_bootstrap_95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                         'per_item_sd_sidecar': {k: msc[k]['sd'] for k in common}, 'per_item_sd_native': {k: mnat[k]['sd'] for k in common}}}


def downstream(vb6, vv2):
    def cls_of(v, defect):
        if v == S:
            return 'QUALIFIED'
        if v == C:
            return 'CONDITIONALLY_INTERPRETABLE'
        if v == N and defect:
            return 'INVALID'
        return 'UNRESOLVED'
    b6_defect = 'REAL_IMPLEMENTATION_REGRESSION' in vb6['classification']
    v2_defect = 'ESTIMATOR_OR_TARGET_DEFECT' in vv2['classification']
    items = {
        'WL126D_consumer_parity (V1 B3 / B6, V4 "B6 passes")': cls_of(vb6['verdict'], b6_defect),
        'LR3_pointwise_sidecar_targets and LR3 H2 training / evaluation (probe s13201, full s13201 / s13202)': cls_of(vv2['verdict'], v2_defect),
    }
    vals = set(items.values())
    if vals == {'QUALIFIED'}:
        verdict = S
    elif 'INVALID' in vals:
        verdict = N
    elif 'UNRESOLVED' in vals:
        verdict = I
    else:
        verdict = C
    return {'verdict': verdict, 'items': items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b6', required=True); ap.add_argument('--v2-sc', required=True); ap.add_argument('--v2-inj', required=True)
    ap.add_argument('--v2-nat', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    vb6 = b6(a.b6)
    vv2 = v2(a.v2_sc, a.v2_inj, a.v2_nat)
    out = {'ORIGINAL_FROZEN_VERDICT': 'NOT_SUPPORTED (int132_v1, unchanged; V1 and V2 NOT_SUPPORTED at Stage B)',
           'AMENDMENT_4_QUALIFICATION_VERDICT': {'A4-B6': {k: v for k, v in vb6.items() if k != 'rows'},
                                                 'A4-V2': vv2, 'A4-DOWNSTREAM': downstream(vb6, vv2)},
           'b6_rows': vb6.get('rows'), 'inputs': vars(a)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    q = out['AMENDMENT_4_QUALIFICATION_VERDICT']
    print('A4-B6', q['A4-B6']['verdict'], q['A4-B6']['classification'])
    print('A4-V2', q['A4-V2']['verdict'], q['A4-V2']['classification'])
    print('A4-DOWNSTREAM', q['A4-DOWNSTREAM']['verdict'])


if __name__ == '__main__':
    main()
