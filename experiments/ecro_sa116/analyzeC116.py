"""WL116 Stage C frozen analysis (protocol stage_C.decision): compact-oracle qualification on HELD_SEEN + FRESH + FRESH2 views.

  python analyzeC116.py ROOT   -> analysis/stageC_metrics.json, analysis/stageC_decision.json
QUALIFIED iff C1-C7 (see protocol). R5 RMSE control = PC4_O.
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_sss113'))
sys.path.insert(0, str(HERE.parent / 'ecro_fd114'))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageB116 as SB  # noqa: E402
import stageC116 as SC  # noqa: E402
import tracer116 as T6  # noqa: E402

ARMS = ('PC4_O', 'CAR_O', 'FINE_O', 'J16_8_O', 'CMP_O')


def transfer(root, rung):
    """C6: s5 form on the FRESH2 probes (query weights from the N9 / N12 W0 captures)."""
    out = {}
    V = SC.fresh2_views()
    for key in C.PROBE_F2_KEYS:
        dg = C.gdigest(V[f'{key}_W0']['g'])
        with np.load(root / 'stageC' / 'capture' / f'capj_{key}_W0.npz') as z:
            q4 = z['n'].astype(np.float64)
        L0 = SB.tables_light(root, dg, 'stageC/conJ')
        q8 = SB.q8_from_q4(q4)
        d = root / 'stageC' / 'probeJ' / f'{dg}_L1'
        W, Sm, meta = SA.load_j(d)
        wk, Lsum = T6.jsums(np.asarray(W), np.asarray(Sm))
        T8k = T6.tables_ka(wk, Lsum, 16, 8, 8); T1k = T6.tables_ka(wk, Lsum, 16, 1, 8)[:, :, :, 0, :]; L8k = SB.lum(T8k).astype(np.float32)
        del wk, Lsum
        wa, La = T6.jsums(np.asarray(W), np.asarray(Sm), 0); La8 = SB.lum(T6.tables_ka(wa, La, 16, 8, 8)); del wa, La
        wb, Lb = T6.jsums(np.asarray(W), np.asarray(Sm), 1); Lb8 = SB.lum(T6.tables_ka(wb, Lb, 16, 8, 8)); del wb, Lb
        en = 0.5 * SB.qw_rel_l1(La8, Lb8, q8)
        g0 = T6.fit_modulation(L0['T8'], L0['T1'], rung); gk = T6.fit_modulation(T8k, T1k, rung)
        es, et = SB.rung_error(gk, rung, T1k, L8k, q8), SB.rung_error(g0, rung, T1k, L8k, q8)
        out[key] = {'e_same': es, 'e_trans': et, 'e_noise': en, 'ratio': et / max(es, en, 1e-30)}
    return out


def main(root):
    root = Path(root); an = root / 'analysis'; an.mkdir(parents=True, exist_ok=True)
    rung = SC.selection()
    V = SC.eval_views(); sd = root / 'stageC' / 'streams'; rows = {}
    for tag, v in V.items():
        if not (sd / f'stream_{tag}_1.npz').exists():
            continue
        r = AA.view_metrics(root, tag, v, sd, ARMS, ctrl_arm='PC4_O')
        r['cls'] = v['cls']; r['key'] = v['key']
        rows[tag] = r
        print('C', tag, v['cls'], r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass']) for a in ARMS}, flush=True)
    C.jd(rows, an / 'stageC_metrics.json')
    R = list(rows.values())
    S = {cls: {a: AA.summary([r for r in R if cls == 'ALL' or r['cls'] == cls], a) for a in ARMS} for cls in ('ALL', 'FRESH2', 'FRESH', 'HELD_SEEN')}
    A_, F2 = S['ALL'], S['FRESH2']
    n = A_['CMP_O']['n']
    def le(x, y, f):
        return x is not None and y is not None and x <= f * y
    c3 = all(le(A_['CMP_O'][k], A_['CAR_O'][k], 0.75) for k in ('ring0_abs_mean', 'contact_near_abs_mean', 'lifted_near_abs_mean') if A_['CAR_O'][k] is not None)
    tr = transfer(root, rung)
    sizes = {}
    G = {'C1': le(A_['CMP_O']['R1L_failing_total'], A_['CAR_O']['R1L_failing_total'], 0.30) and le(F2['CMP_O']['R1L_failing_total'], F2['CAR_O']['R1L_failing_total'], 0.30),
         'C2': A_['FINE_O']['all_pass'] >= 0.8 * n and A_['CMP_O']['all_pass'] >= A_['FINE_O']['all_pass'] - max(2, math.ceil(0.05 * n)),
         'C3': c3,
         'C4': A_['CMP_O']['pass_counts']['R4'] >= max(A_['CAR_O']['pass_counts']['R4'], A_['PC4_O']['pass_counts']['R4']),
         'C5': all(A_['CMP_O']['pass_counts'][k] >= A_['PC4_O']['pass_counts'][k] for k in ('R5a_bias', 'R5b_bias')) and
               all(r['arms']['CMP_O']['pass'].get('R5a_rmse', True) and r['arms']['CMP_O']['pass'].get('R5b_rmse', True) for r in R),
         'C6': bool(tr) and float(np.median([v['ratio'] for v in tr.values()])) <= 1.25,
         'C7': T6.nbasis(rung) <= 16}
    G = {k: bool(v) for k, v in G.items()}
    dec = {'rung': rung, 'J': T6.nbasis(rung), 'summary': S, 'rules': G, 'QUALIFIED': bool(all(G.values())), 'transfer_C6': tr,
           'full_gate_views': {a: A_[a]['all_pass'] for a in ARMS}, 'n_contact_valid': n,
           'max_low_pairing_rel_l1': max(r['low_pairing_rel_l1'] for r in R) if R else None}
    C.jd(dec, an / 'stageC_decision.json')
    print(json.dumps({k: dec[k] for k in ('rung', 'rules', 'QUALIFIED', 'full_gate_views', 'n_contact_valid')}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    import os; sys.stdout.flush(); os._exit(0)
