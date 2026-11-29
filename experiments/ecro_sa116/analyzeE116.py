"""WL116 Stage E / F frozen analysis: learned static correctness, H3 learned adequacy, R6b, dynamic correctness (R7, transitions, rebuild /
revisit, activation continuity), source response (algebraic + empirical) and the Mandatory SSS Gate classification.

  python analyzeE116.py ROOT   -> analysis/stageE_metrics.json, stageF_dynamic.json, stageF_source.json, decision_final.json
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import evalE116 as EE  # noqa: E402
import stageC116 as SC  # noqa: E402
import srcF116 as SF  # noqa: E402
import tracer116 as T6  # noqa: E402

LEARNED = ('B1', 'B2', 'CAR1', 'CAR2', 'CAM1', 'CAM2')
CTRL = {'CAR1': 'B1', 'CAR2': 'B2', 'CAM1': 'B1', 'CAM2': 'B2'}
INDEP = ('HELD_SEEN', 'FRESH', 'FRESH2')


def view(root, tag, v, rung):
    dirs = [root / 'stageE']
    if v['cls'] in INDEP:
        dirs.append(root / 'stageC' / 'streams')
        oracle = {'CAR_O': 'CAR_O', 'CMP_O': 'CMP_O', 'PC4_O': 'PC4_O', 'FINE_O': 'FINE_O'}
    else:
        dirs += [root / 'stageA' / 'streams', root / 'stageB' / 'streams']
        oracle = {'CAR_O': 'CAR', 'CMP_O': f'CMP_{rung}', 'PC4_O': 'PC4', 'FINE_O': 'CARA8'}
    vv = dict(v, ref_root=(C.WL115_ROOT if v['cls'] == 'FRESH' else root if v['cls'] == 'FRESH2' else None))
    arms_all = LEARNED + tuple(f'stale_{a}' for a in ('B1', 'CAR1', 'CAM1')) + tuple(oracle.values())
    r = AA.view_metrics(root, tag, vv, dirs, arms_all, ctrl_arm=None)
    # re-evaluate learned arms with their matched dense control for the R5 RMSE parts
    st, gb = AB.load_refs(vv.get('ref_root') or root, tag, dict(vv, cls='HELD_SEEN' if v['cls'] in ('HELD_SEEN', 'SELECTION') else 'FRESH'))
    ex = []
    for j in range(2):
        e = {}
        for sdir in dirs:
            p = sdir / f'stream_{tag}_{j}.npz'
            if p.exists():
                with np.load(p) as z:
                    e.update({k: z[k] for k in z.files if k.startswith('hl|') or (k.startswith('ro_') and k not in e)})
        ex.append(e)
    arms = [a for a in arms_all if f'hl|{a}' in ex[0]]
    out, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, vv, arms, ex)
    for a in arms:
        ctrl = Mc.get(CTRL.get(a, ''), Mc.get(oracle['PC4_O']) if a in oracle.values() else None)
        o = AB.arm_metrics(Mc[a], Rf, g3, kap, ctrl, out['contact_valid'])
        o['near_high_residual'] = r['arms'][a].get('near_high_residual')
        r['arms'][a] = o
    r['oracle_names'] = oracle; r['cls'] = v['cls']; r['key'] = v['key']; r['seq'] = v.get('seq')
    return r


def h3(rows, cam, car, dense):
    cv = [r for r in rows if r['contact_valid'] and all(a in r['arms'] for a in (cam, car))]
    S = {a: AA.summary(cv, a) for a in (cam, car)}
    red = lambda x, y: (1 - y / x) if x else float('nan')
    on = lambda r, k: r['arms'][r['oracle_names'][k]]['b_near'] if r['oracle_names'][k] in r['arms'] else None
    ok_d = []
    for r in cv:
        bo, bco = on(r, 'CMP_O'), on(r, 'CAR_O')
        if bo is None or bco is None:
            continue
        ok_d.append(abs(r['arms'][cam]['b_near'] - bo) <= 1.25 * abs(r['arms'][car]['b_near'] - bco) + 0.005)
    rows_e = [r for r in rows if cam in r['arms']]
    crit = {'a_R1L_reduction': red(S[car]['R1L_failing_total'], S[cam]['R1L_failing_total']),
            'b_ring0_reduction': red(S[car]['ring0_abs_mean'], S[cam]['ring0_abs_mean']),
            'c_near_abs_reduction': red(S[car]['near_abs_mean'], S[cam]['near_abs_mean']),
            'c_contact_not_worse': (S[cam]['contact_near_abs_mean'] or 0) <= (S[car]['contact_near_abs_mean'] or 0) + 1e-12,
            'c_lifted_not_worse': (S[cam]['lifted_near_abs_mean'] or 0) <= (S[car]['lifted_near_abs_mean'] or 0) + 1e-12,
            'd_excess_fraction': float(np.mean(ok_d)) if ok_d else float('nan'),
            'e_rmse_all_views': bool(all(r['arms'][cam]['pass'].get('R5a_rmse', True) and r['arms'][cam]['pass'].get('R5b_rmse', True) for r in rows_e))}
    p = {'a': crit['a_R1L_reduction'] >= 0.5, 'b': crit['b_ring0_reduction'] >= 0.25,
         'c': crit['c_near_abs_reduction'] >= 0.25 and crit['c_contact_not_worse'] and crit['c_lifted_not_worse'],
         'd': crit['d_excess_fraction'] >= 0.9, 'e': crit['e_rmse_all_views']}
    return {'criteria': crit, 'pass': {k: bool(v) for k, v in p.items()}, 'summary': S}


def r6b(rows, arm):
    by = {}
    for r in rows:
        if r['contact_valid'] and arm in r['arms']:
            by.setdefault(r['key'], []).append(r)
    out = {}
    for k, rr in by.items():
        if len(rr) < 2:
            continue
        b = [x['arms'][arm]['R1_near'] for x in rr]; c = [x['arms'][arm]['R2_contrast'] for x in rr if x['arms'][arm]['R2_contrast']]
        sb = max(x['b'] for x in b) - min(x['b'] for x in b); sc = (max(x['c'] for x in c) - min(x['c'] for x in c)) if c else 0.
        resolved = [np.sign(x['b']) for x in b if x['lo'] > 0 or x['hi'] < 0]
        out[k] = {'spread_b': sb, 'spread_c': sc, 'sign_change': len(set(resolved)) > 1, 'pass': bool(sb <= 0.03 and sc <= 0.03 and len(set(resolved)) <= 1)}
    return out


def dynamic(root, rows, arms):
    seqs = C.sequences(); E = {}
    rb = json.loads((root / 'stageE' / 'rebuild_check.json').read_text()) if (root / 'stageE' / 'rebuild_check.json').exists() else {}
    for sname, q in seqs.items():
        st_rows = []
        for t in range(len(q['states'])):
            st_rows.append({vn: rows.get(f'{sname}_{t}_{vn}') for vn in q['views'] if rows.get(f'{sname}_{t}_{vn}')})
        if not any(st_rows):
            continue
        trans = []
        for t in range(1, len(st_rows)):
            for vn in st_rows[t]:
                a_, b_ = st_rows[t - 1].get(vn), st_rows[t][vn]
                if a_ and a_['contact_valid'] and b_['contact_valid'] and 'mu_near_high_full' in a_ and 'mu_near_high_full' in b_:
                    dmu = b_['mu_near_high_full'] - a_['mu_near_high_full']; se = math.hypot(a_['ref_near_high_se'], b_['ref_near_high_se'])
                    sw = {c: bool(abs(b_['arms'][f'stale_{c}']['b_near']) > abs(b_['arms'][c]['b_near']) + 0.005) for c in ('B1', 'CAR1', 'CAM1') if f'stale_{c}' in b_['arms']}
                    trans.append({'from': t - 1, 'to': t, 'view': vn, 'delta_full_high': dmu, 'se': se, 'resolved': bool(abs(dmu) >= 5 * se), 'stale_worse': sw})
        rev = []
        for i, j in q['revisits']:
            pi, pj = root / 'stageE' / f'table_{sname}_{i}_CAM1.npz', root / 'stageE' / f'table_{sname}_{j}_CAM1.npz'
            if pi.exists() and pj.exists():
                zi, zj = np.load(pi), np.load(pj)
                rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-30)) if a.shape == b.shape else float('inf')
                rev.append({'states': [i, j], **{k: rel(zi[k], zj[k]) for k in ('T4', 'T16', 'G')}, 'w': float(np.abs(zi['w'] - zj['w']).max())})
        cont = []
        for t in range(1, len(q['states'])):
            pa, pb = root / 'stageE' / f'table_{sname}_{t - 1}_CAM1.npz', root / 'stageE' / f'table_{sname}_{t}_CAM1.npz'
            if pa.exists() and pb.exists():
                wa, wb = np.load(pa)['w'], np.load(pb)['w']
                cont.append({'from': t - 1, 'to': t, 'max_abs_dw': float(np.abs(wa - wb).max()), 'cells_switched': int(((wa > 0) != (wb > 0)).sum())})
        track = AA.tracking({k: v for k, v in rows.items()}, {sname: q}, arms).get(sname, {})
        allpass = {a: bool(all(r[vn]['arms'][a]['all_pass'] for r in st_rows for vn in r if a in r[vn]['arms'])) for a in arms}
        E[sname] = {'transitions': trans, 'discriminating': {c: sum(1 for t in trans if t['resolved'] and t['stale_worse'].get(c)) for c in ('B1', 'CAR1', 'CAM1')},
                    'resolved_transitions': sum(1 for t in trans if t['resolved']), 'revisits': rev, 'activation_continuity': cont, 'tracking_R7': track,
                    'gate_all_states': allpass, 'rebuild': {k: v for k, v in rb.items() if k.startswith(sname + '_')}}
    return E


def source_empirical(root):
    out = {}
    for tag, s in SF.setups().items():
        v = s['v']; gbp = root / 'refs' / f'gbuffer_{tag}.npz'
        if not gbp.exists():
            continue
        with np.load(gbp) as z:
            gb = {k: z[k] for k in z.files}
        for L in ('L_b', 'L_ab'):
            st = []; ex = []
            for j in range(2):
                pr = root / 'stageF' / 'refs' / f'ref_{tag}_{L}_{j}.npz'; ps = root / 'stageF' / 'streams' / f'stream_{tag}_{L}_{j}.npz'
                if not (pr.exists() and ps.exists()):
                    break
                with np.load(pr) as z:
                    st.append({k: z[k] for k in z.files if k.startswith('phys_')})
                with np.load(ps) as z:
                    ex.append({k: z[k] for k in z.files})
            if len(st) < 2:
                continue
            vv = dict(v, l=s['lights'][L])
            arms = [k[3:] for k in ex[0] if k.startswith('hl|')]
            o, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, vv, arms, ex)
            o['arms'] = {a: AB.arm_metrics(Mc[a], Rf, g3, kap, Mc.get(CTRL.get(a, '')), o['contact_valid']) for a in arms}
            out[f'{tag}|{L}'] = {'contact_valid': o['contact_valid'], 'low_pairing': o['low_pairing_rel_l1'],
                                 'arms': {a: {'b_near': x['b_near'], 'R1L_failing': x['R1L']['failing'], 'all_pass': x['all_pass'], 'pass': x['pass']} for a, x in o['arms'].items()}}
    return out


def main(root):
    root = Path(root); an = root / 'analysis'; an.mkdir(parents=True, exist_ok=True)
    rung = SC.selection()
    V = EE.all_views(root); rows = {}
    for tag, v in V.items():
        if not (root / 'stageE' / f'stream_{tag}_1.npz').exists():
            continue
        rows[tag] = view(root, tag, v, rung)
        r = rows[tag]
        print('E', tag, v['cls'], r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass'])
                                                       for a in ('CAR1', 'CAM1', 'CAM2') if a in r['arms']}, flush=True)
    C.jd(rows, an / 'stageE_metrics.json')
    R = list(rows.values()); RI = [r for r in R if r['cls'] in INDEP]
    S = {cls: {a: AA.summary([r for r in R if r['cls'] == cls or (cls == 'INDEP' and r['cls'] in INDEP)], a) for a in LEARNED}
         for cls in ('INDEP', 'FRESH2', 'FRESH', 'HELD_SEEN', 'SELECTION')}
    H3 = {f'{cam}_vs_{car}': h3(RI, cam, car, CTRL[cam]) for cam, car in (('CAM1', 'CAR1'), ('CAM2', 'CAR2'))}
    hp = [all(x['pass'].values()) for x in H3.values()]; ab_fail = [not (x['pass']['a'] or x['pass']['b']) for x in H3.values()]
    H3v = 'SUPPORTED' if all(hp) else ('NOT_SUPPORTED' if all(ab_fail) else 'INCONCLUSIVE')
    R6 = {a: r6b(RI, a) for a in LEARNED}
    static = {a: {'contact_valid_views': S['INDEP'][a]['n'] if S['INDEP'][a] else 0, 'all_pass_views': S['INDEP'][a]['all_pass'] if S['INDEP'][a] else 0,
                  'every_view_passes': bool(S['INDEP'][a] and S['INDEP'][a]['all_pass'] == S['INDEP'][a]['n']),
                  'R6b_all': bool(R6[a]) and all(x['pass'] for x in R6[a].values())} for a in LEARNED}
    dyn = dynamic(root, rows, LEARNED)
    C.jd(dyn, an / 'stageF_dynamic.json')
    src = {'algebraic': json.loads((an / 'source_response.json').read_text()) if (an / 'source_response.json').exists() else None,
           'empirical': source_empirical(root)}
    C.jd(src, an / 'stageF_source.json')
    r7 = {a: bool(all(v_['pass'] for s in dyn.values() for v_ in s['tracking_R7'].get(a, {}).values()) and any(s['tracking_R7'].get(a) for s in dyn.values())) for a in LEARNED}
    dyn_ok = {a: bool(r7[a] and all(s['gate_all_states'].get(a, False) for s in dyn.values())) for a in LEARNED}
    partial = all(static[a]['every_view_passes'] and static[a]['R6b_all'] and dyn_ok[a] for a in ('CAM1', 'CAM2'))
    gate = 'PARTIALLY_RESOLVED' if partial else 'NOT_RESOLVED'
    dec = {'rung': rung, 'summary': S, 'H3': H3, 'H3_verdict': H3v, 'R6b': R6, 'static': static, 'R7_all': r7, 'dynamic_all_states_pass': dyn_ok,
           'source_algebraic_pass': bool(src['algebraic'] and all(x['pass_algebraic'] for x in src['algebraic'].values())),
           'R9': 'NOT_RUN (frozen condition: static and dynamic gates for both seeds)' if not partial else 'ELIGIBLE (see Stage G)',
           'R3': 'NOT_RUN (no optimised runtime operating point; experiment-local Dr.Jit runtime)', 'MANDATORY_SSS_GATE': gate}
    C.jd(dec, an / 'decision_final.json')
    print(json.dumps({k: dec[k] for k in ('H3_verdict', 'static', 'R7_all', 'dynamic_all_states_pass', 'source_algebraic_pass', 'MANDATORY_SSS_GATE')}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    import os; sys.stdout.flush(); os._exit(0)
