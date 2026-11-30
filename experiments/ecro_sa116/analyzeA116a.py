"""WL116A Stage A1 / A3 analysis (protocol protocol/sa116a.json).

  python analyzeA116a.py precision ROOT N [TAG ...]  precision qualification of the N-tables at the listed views (default: the pilot views)
                                                    -> analysis/precision_n{N}.json
  python analyzeA116a.py decide ROOT N              the ORIGINAL WL116 Stage A rule on the N-tables at every SELECTION view + precision on
                                                    the full set + replica agreement + comparison with WL116 + the WL116A outcome class
                                                    -> analysis/stageA3_metrics_n{N}.json, analysis/stageA3_decision.json
Precision rules (frozen; evaluated per view with the two independent parity half tables of the SAME level, each N / 2 per slot; the
half-difference (h0 - h1) / 2 has exactly the pooled-table noise variance; camera-path noise cancels because all tables are read with the
same streams):
  P1 silhouette: table-noise relative RMSE of the pooled table <= 0.5 x the R5a limit (1.10 x RMSE of PC4 at that view)
  P2 windows:    99th percentile over R1L windows of the pooled-table noise SD of e_w (1-dof half-difference estimates averaged over 5 x 5
                 neighbouring window centres) <= 0.5 % (tau / 6)
  P3 regional:   |b_h0 - b_h1| / 2 <= 0.3 % (tau / 10) for the near ROI and every R4 ring
  for J16_8 and CARA8. A level is PRECISION_QUALIFIED on a view set iff P1-P3 hold at every view of the set.
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import stageA116 as SA  # noqa: E402
from a1_116a import window_stats  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

PILOT = ('F3_W0', 'F0_V0', 'SEQ_A_lift_3_V0', 'SEQ_B_slide_2_V0')
ARMS = ('PC4', 'CAR', 'J4_1', 'J4_4', 'J4_8', 'J16_1', 'J16_4', 'J16_8', 'CARA4', 'CARA8', 'J16_8h0', 'J16_8h1', 'CARA8h0', 'CARA8h1', 'Q16_1', 'Q16_4')
WL116_METRICS = C.REPO / 'results' / 'ecro_sa116' / 'vislab70' / 'analysis' / 'stageA_metrics.json'


def precision_view(root, N, tag, v):
    sd = root / 'stageA' / f'streams_n{N}'
    st, gb = AB.load_refs(root, tag, dict(v, cls='HELD_SEEN'))
    ex = []
    for j in range(2):
        with np.load(sd / f'stream_{tag}_{j}.npz') as z:
            ex.append({k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')})
    arms = ['PC4', 'J16_8', 'J16_8h0', 'J16_8h1', 'CARA8', 'CARA8h0', 'CARA8h1']
    out, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, arms, ex)
    cen = g3['win_floor'] | g3['win_sphere_low'] | g3['silhouette']
    sil = g3['silhouette']
    ref = 0.5 * (Rf[0] + Rf[1]); refm = float(np.mean(ref[sil] ** 2)) ** 0.5 if sil.any() else float('nan')
    limit = 1.10 * MX.rel_rmse(Mc['PC4'], Rf, sil)
    res = {'contact_valid': out['contact_valid']}
    for a in ('J16_8', 'CARA8'):
        h0 = [m for m in Mc[f'{a}h0']]; h1 = [m for m in Mc[f'{a}h1']]
        dimg = (0.5 * (h0[0] + h0[1]) - 0.5 * (h1[0] + h1[1])) / 2
        p1 = math.sqrt(float(np.mean(dimg[sil] ** 2))) / refm if sil.any() else 0.0
        e0, _, _ = window_stats(Mc[f'{a}h0'], Rf, cen, kap); e1, _, _ = window_stats(Mc[f'{a}h1'], Rf, cen, kap)
        ys, xs = np.nonzero(cen)
        iv = np.zeros(cen.shape); im = np.zeros(cen.shape); iv[ys, xs] = ((e0 - e1) / 2) ** 2; im[ys, xs] = 1
        vs = (uniform_filter(iv, 5) / np.maximum(uniform_filter(im, 5), 1e-12))[ys, xs]
        p2 = float(np.percentile(np.sqrt(vs), 99))
        p3 = []
        for m in ([g3['near']] if g3['near'].any() else []) + [x for x in g3['rings'] if x.any()]:
            b0 = MX.rel_bias(Mc[f'{a}h0'], Rf, m, kap)['b']; b1 = MX.rel_bias(Mc[f'{a}h1'], Rf, m, kap)['b']
            p3.append(abs(b0 - b1) / 2)
        p3m = max(p3) if p3 else 0.0
        res[a] = {'P1_sil_noise_rmse': p1, 'P1_limit_half': 0.5 * limit, 'P1': bool(p1 <= 0.5 * limit),
                  'P2_window_noise_sd_p99': p2, 'P2': bool(p2 <= 0.005), 'P3_max_half_bias_diff': p3m, 'P3': bool(p3m <= 0.003)}
        res[a]['qualified'] = bool(res[a]['P1'] and res[a]['P2'] and res[a]['P3'])
    return res


def precision(root, N, tags=None):
    root = Path(root); V = SA.views(); out = {}
    for tag in (tags or PILOT):
        key, dg, g, l, cam, seeds = V[tag]
        out[tag] = precision_view(root, int(N), tag, {'g': g, 'l': l, 'key': key})
        print('PRECISION', N, tag, {a: (out[tag][a]['qualified'], round(100 * out[tag][a]['P1_sil_noise_rmse'], 3), round(100 * out[tag][a]['P1_limit_half'], 3),
                                        round(100 * out[tag][a]['P2_window_noise_sd_p99'], 3), round(100 * out[tag][a]['P3_max_half_bias_diff'], 3)) for a in ('J16_8', 'CARA8')}, flush=True)
    q = bool(all(out[t][a]['qualified'] for t in out for a in ('J16_8', 'CARA8')))
    res = {'N': int(N), 'views': out, 'PRECISION_QUALIFIED': q}
    (root / 'analysis').mkdir(parents=True, exist_ok=True)
    C.jd(res, root / 'analysis' / f'precision_n{N}{"" if tags is None else "_custom"}.json')
    print('PRECISION_QUALIFIED', N, q, flush=True)
    return res


def decide(root, N):
    root = Path(root); N = int(N); V = SA.views(); sd = root / 'stageA' / f'streams_n{N}'; rows = {}; prec = {}
    for tag, (key, dg, g, l, cam, seeds) in V.items():
        if not (sd / f'stream_{tag}_1.npz').exists():
            continue
        v = {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key}
        r = AA.view_metrics(root, tag, v, sd, ARMS)
        r['key'] = key; r['capture'] = tag in C.CAPTURE_VIEWS
        rows[tag] = r
        if r['contact_valid']:
            prec[tag] = precision_view(root, N, tag, v)
        print('A3', N, tag, r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass'])
                                                 for a in ('J16_4', 'J16_8', 'CARA8') if a in r['arms']}, flush=True)
    C.jd({'rows': rows, 'precision': prec}, root / 'analysis' / f'stageA3_metrics_n{N}.json')
    R = list(rows.values())
    S = {a: AA.summary(R, a) for a in ARMS}
    seqs = {k: v for k, v in C.C115.sequences().items() if k in C.SELECTION_SEQ}
    track = AA.tracking(rows, seqs, ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8'))
    n_cv = S['J16_8']['n']; need = math.ceil(0.9 * n_cv)
    joint = bool(S['J16_8']['all_pass'] >= need and AA.r7_all(track, 'J16_8'))
    form = bool(S['CARA8']['all_pass'] >= need and AA.r7_all(track, 'CARA8'))
    pq = {a: float(np.mean([p[a]['qualified'] for p in prec.values()])) for a in ('J16_8', 'CARA8')}
    precise = bool(pq['J16_8'] >= 0.9)
    outcome = ('D_JOINT_AND_FORM_ADEQUATE' if joint and form else 'C_FORM_NOT_ADEQUATE' if joint else
               'B_JOINT_REPRESENTATION_NOT_ADEQUATE' if precise else 'A_PRECISION_UNRESOLVED')
    # replica agreement: gate pass / fail of the two half tables, per view (each half has N / 2 per slot)
    agree = {a: float(np.mean([r['arms'][f'{a}h0']['all_pass'] == r['arms'][f'{a}h1']['all_pass'] for r in R if r['contact_valid'] and f'{a}h0' in r['arms']]))
             for a in ('J16_8', 'CARA8')}
    hist = json.loads(WL116_METRICS.read_text()) if WL116_METRICS.exists() else {}
    per_view = {t: {'WL116_J16_8_all_pass': hist[t]['arms']['J16_8']['all_pass'] if t in hist else None, 'J16_8_all_pass': r['arms']['J16_8']['all_pass'],
                    'WL116_J16_8_R1L': hist[t]['arms']['J16_8']['R1L']['failing'] if t in hist else None, 'J16_8_R1L': r['arms']['J16_8']['R1L']['failing'],
                    'failing_classes': [k for k, x in r['arms']['J16_8']['pass'].items() if not x]} for t, r in rows.items() if r['contact_valid']}
    dec = {'N': N, 'n_contact_valid': n_cv, 'need_all_pass': need, 'summary': S, 'tracking_R7': track, 'R7_all': {a: AA.r7_all(track, a) for a in track and ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8')},
           'JOINT_ADEQUATE': joint, 'FORM_ADEQUATE': form, 'precision_fraction': pq, 'PRECISE_FULL_SET': precise, 'OUTCOME': outcome,
           'PROCEED': bool(joint and form), 'replica_gate_agreement': agree, 'per_view_vs_WL116': per_view,
           'max_low_pairing_rel_l1': max(r['low_pairing_rel_l1'] for r in R) if R else None}
    C.jd(dec, root / 'analysis' / 'stageA3_decision.json')
    print(json.dumps({k: dec[k] for k in ('N', 'n_contact_valid', 'need_all_pass', 'JOINT_ADEQUATE', 'FORM_ADEQUATE', 'precision_fraction', 'OUTCOME')}), flush=True)
    print(json.dumps({a: (S[a]['all_pass'], S[a]['R1L_failing_total'], round(100 * S[a]['near_bias_mean'], 2)) for a in ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8') if S.get(a)}), flush=True)


if __name__ == '__main__':
    cmd, root, N, *rest = sys.argv[1:]
    if cmd == 'precision':
        precision(root, N, rest or None)
    else:
        decide(root, N)
    import os; sys.stdout.flush(); os._exit(0)
