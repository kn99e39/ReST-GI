"""WL116 Stage A analysis (SELECTION only): approved 3 % gate quantities of every arm at every SELECTION view (metrics113.gate3 via the
WL115 analyzeB115 helpers, unchanged), R7 tracking of the oracle arms over the tracked SELECTION sequences, spatial / angular / joint
attribution, projection-measure and estimator-noise diagnostics, event-2 query distributions and the frozen Stage A decision.

  python analyzeA116.py ROOT     -> analysis/stageA_metrics.json, analysis/stageA_decision.json, analysis/stageA_queries.json
Frozen Stage A decision (protocol sa116.json stage_A.decision):
  JOINT_ADEQUATE  iff J16_8 passes the full approved static gate (R1, R1L, R2, R3 bias, R4, R5a / R5b bias, R5a / R5b RMSE <= 1.10 x PC4)
                  at >= 90 % of the contact-valid SELECTION views AND passes R7 (slope 1 +- 0.1, corr >= 0.98) at every tracked view.
  FORM_ADEQUATE   the same rule for CARA8 (the CAR-blend deployable form with the explicit 8 x 8 sub-bins).
  PROCEED         iff JOINT_ADEQUATE and FORM_ADEQUATE; otherwise the learned path stops (mechanism reported).
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_sss113'))
sys.path.insert(0, str(HERE.parent / 'ecro_fd114'))
import common116 as C  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import stageA116 as SA  # noqa: E402

ARMS_ALL = ('PC4', 'CAR', 'J4_1', 'J4_4', 'J4_8', 'J16_1', 'J16_4', 'J16_8', 'CARA4', 'CARA8')
ARMS_CAP = ('Q16_1', 'Q16_4', 'J16_8h0', 'J16_8h1')
REQS = ('R1', 'R1L', 'R2', 'R3_bias', 'R4', 'R5a_bias', 'R5b_bias', 'R5a_rmse', 'R5b_rmse')


def view_metrics(root, tag, v, stream_dir, arms_wanted, ctrl_arm='PC4'):
    """Gate quantities of every arm present in the streams of one view (+ near HIGH residual for R7)."""
    vv = dict(v, cls='HELD_SEEN') if v.get('cls') in (None, 'SELECTION', 'HELD_SEEN') else dict(v, cls='FRESH')
    st, gb = AB.load_refs(v.get('ref_root') or root, tag, vv)                 # FRESH: WL115 refs; FRESH2: this batch's refs
    ex = []
    dirs = stream_dir if isinstance(stream_dir, (list, tuple)) else [stream_dir]
    for j in range(2):
        e = {}
        for sdir in dirs:
            with np.load(sdir / f'stream_{tag}_{j}.npz') as z:
                if e:
                    assert np.abs(z['ro_e1'] - e['ro_e1']).max() <= 1e-4 * max(np.abs(e['ro_e1']).max(), 1e-9) + 1e-6, 'LOW pairing across stream files'
                    e.update({k: z[k] for k in z.files if k.startswith('hl|')})
                else:
                    e = {k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')}
        ex.append(e)
    arms = [a for a in arms_wanted if f'hl|{a}' in ex[0]]
    out, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, arms, ex)
    h = [st[j]['phys_h'].astype(np.float64) + st[j]['phys_c7_12'] + st[j]['phys_c13_24'] for j in range(2)]
    if reg['near'].any():
        out['mu_near_high_full'] = MX.region_mean_lum(0.5 * (h[0] + h[1]), reg['near'])
        d = MX.lum(h[0][reg['near']]) - MX.lum(h[1][reg['near']])
        out['ref_near_high_se'] = float(math.sqrt(kap * d.var(ddof=1) / (4 * d.size)))
    ctrl = Mc.get(ctrl_arm)
    for a in arms:
        o = AB.arm_metrics(Mc[a], Rf, g3, kap, ctrl, out['contact_valid'])
        if reg['near'].any():
            res = [ex[j][f'hl|{a}'].astype(np.float64) - h[j] for j in range(2)]
            o['near_high_residual'] = float(MX.lum(0.5 * (res[0] + res[1])[reg['near']]).mean())
        o['contact_bias'] = o['b_near']
        out['arms'][a] = o
    return out


def summary(rows, arm):
    cv = [r for r in rows if r['contact_valid'] and arm in r['arms']]
    if not cv:
        return None
    P = lambda req: int(sum(r['arms'][arm]['pass'].get(req, True) for r in cv))
    r0 = [abs(r['arms'][arm]['R4_rings'][0]['b']) for r in cv if not math.isnan(r['arms'][arm]['R4_rings'][0]['b'])]
    lif = [r['arms'][arm]['b_near'] for r in cv if r['lifted']]
    con = [r['arms'][arm]['b_near'] for r in cv if not r['lifted']]
    return {'n': len(cv), 'all_pass': int(sum(r['arms'][arm]['all_pass'] for r in cv)), 'pass_counts': {k: P(k) for k in REQS},
            'R1L_failing_total': int(sum(r['arms'][arm]['R1L']['failing'] for r in cv)),
            'R1L_views_failing': int(sum(r['arms'][arm]['R1L']['failing'] > 0 for r in cv)),
            'R1L_max_abs_e_median': float(np.median([r['arms'][arm]['R1L']['max_abs_e'] for r in cv])),
            'ring0_abs_mean': float(np.mean(r0)) if r0 else None,
            'near_bias_mean': float(np.mean([r['arms'][arm]['b_near'] for r in cv])),
            'near_abs_mean': float(np.mean([abs(r['arms'][arm]['b_near']) for r in cv])),
            'contact_near_mean': float(np.mean(con)) if con else None, 'contact_near_abs_mean': float(np.mean(np.abs(con))) if con else None,
            'lifted_near_mean': float(np.mean(lif)) if lif else None, 'lifted_near_abs_mean': float(np.mean(np.abs(lif))) if lif else None,
            'n_lifted': len(lif)}


def tracking(rows_by_tag, seqs, arms):
    """R7 per tracked sequence and view: slope / corr of the predicted near-HIGH change vs the reference change."""
    out = {}
    for sname, q in seqs.items():
        if not (q.get('gaps') is not None or q.get('track_states')):
            continue
        idx = q.get('track_states') or list(range(len(q['states'])))
        tk = {}
        for a in arms:
            per = {}
            for vn in q['views']:
                rr = [rows_by_tag.get(f'{sname}_{t}_{vn}') for t in idx]
                rr = [r for r in rr if r and r['contact_valid'] and a in r['arms'] and 'mu_near_high_full' in r]
                if len(rr) < 3:
                    continue
                ref = np.array([r['mu_near_high_full'] for r in rr]); pred = ref + np.array([r['arms'][a]['near_high_residual'] for r in rr])
                dr_, dp_ = ref - ref[0], pred - pred[0]
                slope = float(dr_ @ dp_ / max(dr_ @ dr_, 1e-30)); corr = float(np.corrcoef(dr_, dp_)[0, 1])
                per[vn] = {'slope': slope, 'corr': corr, 'pass': bool(abs(slope - 1) <= 0.1 and corr >= 0.98), 'n_states': len(rr)}
            tk[a] = per
        out[sname] = tk
    return out


def r7_all(track, arm):
    vals = [v['pass'] for s in track.values() for v in s.get(arm, {}).values()]
    return bool(vals) and all(vals)


def decomposition(S):
    """Spatial / angular / joint / interaction contributions relative to J4_1 (nested 4 x 4, no angular split)."""
    keys = ('R1L_failing_total', 'near_bias_mean', 'ring0_abs_mean', 'lifted_near_abs_mean', 'contact_near_abs_mean', 'all_pass')
    out = {}
    for Ka in (4, 8):
        d = {}
        for k in keys:
            b, s, a, j = (S[x][k] if S.get(x) else None for x in ('J4_1', 'J16_1', f'J4_{Ka}', f'J16_{Ka}'))
            if None in (b, s, a, j):
                continue
            d[k] = {'base_J4_1': b, 'spatial': s - b, 'angular': a - b, 'joint': j - b, 'interaction': (j - b) - (s - b) - (a - b)}
        out[f'Ka{Ka}'] = d
    return out


def query_distribution(root):
    """Event-2 query distribution on the support from the capture counts (light independent): per view, query share on sphere / floor
    support patches, per bin row and per fz quarter, and the query-weighted relative U-vs-Q difference per fz quarter."""
    out = {}
    V = SA.views()
    for tag in C.CAPTURE_VIEWS:
        p = root / 'stageA' / 'capture' / f'capj_{tag}.npz'
        if not p.exists():
            continue
        key, dg, g, l, cam, _ = V[tag]
        with np.load(p) as z:
            n = z['n'].astype(np.float64); t = np.stack([z[f't{c}'] for c in range(3)], -1).astype(np.float64)
            h = np.stack([z[f'h{c}'] for c in range(3)], -1).astype(np.float64); pids = z['pids']
        Ft = SA.fine_tables(root, dg)
        U4 = Ft['J16_4']                                                             # [P,256,NB,16,3]
        lumw = np.array([0.2126, 0.7152, 0.0722])
        Ql = (h @ lumw) / np.maximum(t @ lumw, 1e-30); Ul = U4 @ lumw
        sph = pids >= 1238
        rec = {'total_support_queries': float(n.sum())}
        for nm, sel in (('sphere', sph), ('floor', ~sph)):
            ns = n[sel]
            rows = np.arange(64) // 16
            fzq = np.arange(16) // 4
            rel = np.where((ns > 0) & (Ul[sel] > 0), Ql[sel] / np.maximum(Ul[sel], 1e-30) - 1, 0.)
            rec[nm] = {'share': float(ns.sum() / max(n.sum(), 1)),
                       'row_share': [float(ns[:, :, rows == r].sum() / max(ns.sum(), 1)) for r in range(4)],
                       'fz_quarter_share': [float(ns[..., fzq == q].sum() / max(ns.sum(), 1)) for q in range(4)],
                       'Q_over_U_minus1_by_fz_quarter': [float((rel[..., fzq == q] * ns[..., fzq == q]).sum() / max(ns[..., fzq == q].sum(), 1)) for q in range(4)],
                       'Q_over_U_minus1_query_weighted': float((rel * ns).sum() / max(ns.sum(), 1))}
        out[tag] = rec
        del Ft
    return out


def main(root):
    root = Path(root); an = root / 'analysis'; an.mkdir(parents=True, exist_ok=True)
    V = SA.views(); sd = root / 'stageA' / 'streams'
    rows = {}
    for tag, (key, dg, g, l, cam, seeds) in V.items():
        if not (sd / f'stream_{tag}_1.npz').exists():
            continue
        v = {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key}
        r = view_metrics(root, tag, v, sd, ARMS_ALL + ARMS_CAP)
        r['cls'] = 'SELECTION'; r['key'] = key; r['capture'] = tag in C.CAPTURE_VIEWS
        rows[tag] = r
        print('A', tag, r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass'])
                                             for a in ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA8') if a in r['arms']}, flush=True)
    C.jd(rows, an / 'stageA_metrics.json')
    R = list(rows.values()); cap = [r for r in R if r['capture']]
    S = {a: summary(R, a) for a in ARMS_ALL}
    Sc = {a: summary(cap, a) for a in ARMS_ALL + ARMS_CAP}
    seqs = {k: v for k, v in C.C115.sequences().items() if k in C.SELECTION_SEQ}
    track = tracking(rows, seqs, ARMS_ALL)
    noise = {}
    for r in cap:
        if all(a in r['arms'] for a in ('J16_8h0', 'J16_8h1')):
            a0, a1 = r['arms']['J16_8h0'], r['arms']['J16_8h1']
            noise[r['key']] = {'near_bias_half_diff': abs(a0['b_near'] - a1['b_near']) / 2 if a0['b_near'] is not None else None,
                               'R1L_failing_h0_h1': [a0['R1L']['failing'], a1['R1L']['failing']], 'max_e_h0_h1': [a0['R1L']['max_abs_e'], a1['R1L']['max_abs_e']]}
    n_cv = S['J16_8']['n'] if S.get('J16_8') else 0
    need = math.ceil(0.9 * n_cv)
    joint = bool(S.get('J16_8') and S['J16_8']['all_pass'] >= need and r7_all(track, 'J16_8'))
    form = bool(S.get('CARA8') and S['CARA8']['all_pass'] >= need and r7_all(track, 'CARA8'))
    mech = None
    if not joint:
        qa = Sc.get('Q16_4'); ja = Sc.get('J16_8'); j4 = S.get('J16_4'); j8 = S.get('J16_8')
        if qa and ja and qa['all_pass'] >= 7 and ja['all_pass'] <= qa['all_pass'] - 2:
            mech = 'MEASURE_LIMIT_REMAINS_AT_TESTED_RESOLUTION'
        elif j4 and j8 and j8['R1L_failing_total'] <= 0.5 * j4['R1L_failing_total']:
            mech = 'ANGULAR_NOT_CONVERGED_AT_KA8'
        else:
            mech = 'OTHER_UNATTRIBUTED'
    dec = {'n_contact_valid': n_cv, 'need_all_pass': need, 'summary': S, 'summary_capture_views': Sc, 'tracking_R7': track,
           'R7_all': {a: r7_all(track, a) for a in ARMS_ALL}, 'decomposition': decomposition(S), 'estimator_noise_half_tables': noise,
           'JOINT_ADEQUATE': joint, 'FORM_ADEQUATE': form, 'PROCEED': bool(joint and form), 'mechanism_if_not_adequate': mech,
           'max_low_pairing_rel_l1': max(r['low_pairing_rel_l1'] for r in R) if R else None}
    C.jd(dec, an / 'stageA_decision.json')
    try:
        C.jd(query_distribution(root), an / 'stageA_queries.json')
    except Exception as e:                                         # diagnostic only; recorded, never silent
        C.jd({'error': repr(e)}, an / 'stageA_queries.json')
    print(json.dumps({k: dec[k] for k in ('n_contact_valid', 'need_all_pass', 'JOINT_ADEQUATE', 'FORM_ADEQUATE', 'PROCEED', 'mechanism_if_not_adequate')}), flush=True)
    print(json.dumps({a: (S[a]['all_pass'], S[a]['R1L_failing_total'], round(100 * S[a]['near_bias_mean'], 2)) for a in ARMS_ALL if S.get(a)}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    import os; sys.stdout.flush(); os._exit(0)
