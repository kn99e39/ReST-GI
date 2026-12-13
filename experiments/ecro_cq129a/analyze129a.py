"""WL129A verdicts (protocol cq129a_v1): python analyze129a.py RESULTS_DIR WL129_RESULTS_DIR OUT.json

RESULTS_DIR holds eval_<case>.json and repro_<case>_<k>.json; WL129_RESULTS_DIR is the WL129 results root (G/G_<case>.json,
contracts/contracts_<case>.json) for the reproduction of the original failures (experiment A).
"""
import json
import sys
from pathlib import Path

CASES = ['H1', 'H2', 'H3', 'lr3', 'bmw', 'R1']
WL129_CASES = ['H1', 'H2', 'H3', 'lr3', 'bmw']


def load(p):
    return json.load(open(p, encoding='utf8'))


def steps(ev):
    for ed in ev['edits']:
        for s in ed['steps']:
            yield ed['id'], s


def main(rdir, wdir, out):
    rdir, wdir = Path(rdir), Path(wdir)
    prot = load(Path(__file__).resolve().parent / 'protocol' / 'cq129a.json')
    C = prot['constants']
    ev = {c: load(rdir / f'eval_{c}.json') for c in CASES}
    res = {'protocol': prot['id'], 'cases': {}}
    # ---------------- A: reproduction of the WL129 failures (B1-Historical)
    repA = {}
    for c in WL129_CASES:
        g = load(wdir / 'G' / f'G_{c}.json'); ct = load(wdir / 'contracts' / f'contracts_{c}.json')
        rows = []
        for ed_w, ed_n in zip(g['edits'], ev[c]['edits']):
            assert ed_w['id'] == ed_n['id']
            for sw, sn in zip(ed_w['steps'], ed_n['steps']):
                rw = sw['B1']['relation']; rn = sn['wl129_frozen_relation_H']
                rows.append({'edit': ed_w['id'], 'step': sw['step'],
                             'relation_equal': all(rw[k] == rn[k] for k in ('records', 'changed', 'invalidated', 'uncovered')),
                             'wl129_uncovered': rw['uncovered'], 'wl129a_uncovered': rn['uncovered'],
                             'wl129_changed': rw['changed'], 'wl129a_changed': rn['changed'],
                             'bary_equal': sw['B1']['posed_bary_excess_max'] == sn['identity']['posed_bary_excess_max'],
                             'wl129_bary': sw['B1']['posed_bary_excess_max'], 'wl129a_bary': sn['identity']['posed_bary_excess_max'],
                             'lookup_equal': sw['B1']['lookup'] == sn['lookup_H']})
        repA[c] = {'roundtrip_wl129': ct['B1']['roundtrip']['disagree'],
                   'roundtrip_wl129a': ev[c]['addressing']['roundtrip']['disagree'],
                   'gpu_lookup_T0_identical': ct['B1']['gpu_lookup'] == ev[c]['addressing']['gpu_lookup_T0_H'],
                   'gpu_lookup_T0_both_agree_1': ct['B1']['gpu_lookup']['agree'] == 1.0
                   and ev[c]['addressing']['gpu_lookup_T0_H']['agree'] == 1.0,
                   'gpu_lookup_T0_hits': [ct['B1']['gpu_lookup']['hits'], ev[c]['addressing']['gpu_lookup_T0_H']['hits']],
                   'steps': rows,
                   'all_reproduced': (ct['B1']['roundtrip']['disagree'] == ev[c]['addressing']['roundtrip']['disagree'])
                   and all(r['relation_equal'] and r['bary_equal'] for r in rows)}
    res['A_reproduction'] = repA
    # ---------------- I identity
    fI = []
    for c in CASES:
        for eid, s in steps(ev[c]):
            i = s['identity']
            if not (i['N'] == i['N_T0'] and i['ids_equal'] and i['area_identical'] and i['frame_transport_err_max'] <= 1e-6):
                fI.append((c, eid, s['step'], 'identity'))
            for arm in ('H', 'Q'):
                if 'return_to_T0' in s[arm] and not s[arm]['return_to_T0']['record_exact']:
                    fI.append((c, eid, s['step'], arm, 'return'))
        f = ev[c]['final_T0']
        if not (f['H_equal_T0'] and f['Q_equal_T0']):
            fI.append((c, 'final_T0'))
    # ---------------- II addressing
    fII, orig_C1 = [], {}
    for c in CASES:
        a = ev[c]['addressing']
        n = a['roundtrip']['disagree']
        orig_C1[c] = {'disagree': n, 'points': a['roundtrip']['points'], 'pass': n == 0}
        if not (a['exact_reclip']['artifact_pieces'] == n and a['exact_reclip']['same_object_and_class'] == n):
            fII.append((c, 'C1_Q'))
        for tag, lk in (('T0_H', a['gpu_lookup_T0_H']), ('T0_Q', a['gpu_lookup_T0_Q'])):
            if lk['agree'] != 1.0 or lk.get('explicit_vs_historical_disagree', 0):
                fII.append((c, tag))
        csas = [('T0', ev[c]['T0']['csa_reference'])] + [(f'{eid}:{s["step"]}', s['csa_reference']) for eid, s in steps(ev[c])]
        for eid, s in steps(ev[c]):
            if s['lookup_H']['agree'] != 1.0 or s['lookup_Q']['agree'] != 1.0 or s['lookup_Q']['explicit_vs_historical_disagree']:
                fII.append((c, eid, s['step'], 'lookup'))
        for tag, r in csas:
            if r['canon_disagree_outside_margin'] or r['npass_disagree_outside_margin'] or r['resid_disagree_outside_margin'] or r['address_disagree']:
                fII.append((c, tag, 'csa'))
    # ---------------- III correspondence
    fIII, orig_bary = [], {}
    for c in CASES:
        bm = [ev[c]['T0']['identity']['posed_bary_excess_max']] + [s['identity']['posed_bary_excess_max'] for _, s in steps(ev[c])]
        orig_bary[c] = {'max': max(bm), 'pass': max(bm) <= 1e-5}
        for tag, r in [('T0', ev[c]['T0']['correspondence'])] + [(f'{eid}:{s["step"]}', s['correspondence']) for eid, s in steps(ev[c])]:
            if r['fail_exact'] or r['fail_renderer']:
                fIII.append((c, tag, r['fail_exact'], r['fail_renderer']))
    # ---------------- IV stability
    fIV, residual, histIV = [], 0, {}
    for c in CASES:
        residual += ev[c]['T0']['Q_flags']['residual']
        if not ev[c]['T0']['Q_repeat_equal']:
            fIV.append((c, 'T0 repeat'))
        hs = 0
        for eid, s in steps(ev[c]):
            residual += s['Q_flags']['residual']
            if not s['repeat']['Q']:
                fIV.append((c, eid, s['step'], 'repeat'))
            for md in ('stability_vs_prev_full', 'stability_vs_T0'):
                if s['Q'][md]['unexplained']:
                    fIV.append((c, eid, s['step'], md, s['Q'][md]['unexplained']))
                hs += s['H'][md]['unexplained']
        histIV[c] = hs
    # ---------------- V validity
    fV = []
    for c in CASES:
        for eid, s in steps(ev[c]):
            if not s['coincidence']['incremental_equals_full']:
                fV.append((c, eid, s['step'], 'pairs'))
            for md in ('consecutive', 'T0'):
                m = s['Q'][md]
                if m['legit']['coverage'] != 1.0:
                    fV.append((c, eid, s['step'], md, 'coverage', m['legit']['uncovered']))
                r = m['reconstruction_vs_full']
                if not (r['record_exact'] and r['operator_equal']):
                    fV.append((c, eid, s['step'], md, 'reconstruction', r['records_diff'], r['operator_maxabs']))
                if m['residual_full_not_invalidated']:
                    fV.append((c, eid, s['step'], md, 'residual'))
    # ---------------- VI utility
    fVI, util = [], []
    for c in CASES:
        for eid, s in steps(ev[c]):
            for md in ('consecutive', 'T0'):
                m = s['Q'][md]
                util.append({'case': c, 'edit': eid, 'step': s['step'], 'mode': md, 'invalidated_frac': m['legit']['invalidated_frac'],
                             'changed_frac': m['legit']['changed_frac'], 'selectivity': m['selectivity_changed_over_invalidated'],
                             'partial_s': m['partial_s'], 'full_s': s['timing_s']['Q_full']})
                if md == 'T0' and s.get('pose_is_identity'):
                    continue                      # nothing moved relative to T0: not a moved step in T0 mode
                if m['legit']['invalidated_frac'] > C['utility_max_invalidated_frac']:
                    fVI.append((c, eid, s['step'], md, m['legit']['invalidated_frac']))
    # ---------------- VII reproducibility
    fVII, rep7 = [], {}
    for c in CASES:
        e0 = ev[c]
        first = e0['edits'][0]['steps'][0]
        ref = {'tables': e0['tables_pairs_hash'], 'T0_Q': e0['T0']['hash_Q'], 'T0_H': e0['T0']['hash_H'],
               'step0_Q': first['hash_Q'], 'step0_H': first['hash_H']}
        rows = []
        for k in range(int(C['repro_processes'])):
            p = rdir / f'repro_{c}_{k}.json'
            if not p.exists():
                fVII.append((c, k, 'missing')); continue
            r = load(p)
            row = {'tables': r['tables_pairs_hash'] == ref['tables'] and r['reload_tables_pairs_hash'] == ref['tables'],
                   'step0_pairs': r['step0_pairs_hash'] == first['pairs_hash'],
                   'Q': all(r[t]['Q'] == ref['T0_Q'] for t in ('T0', 'T0_return', 'T0_reload')) and r['step0']['Q'] == ref['step0_Q'],
                   'H': all(r[t]['H'] == ref['T0_H'] for t in ('T0', 'T0_return', 'T0_reload')) and r['step0']['H'] == ref['step0_H'],
                   'Q_flags_all_equal_T0': len({r[t]['Q_flags_all'] for t in ('T0', 'T0_return', 'T0_reload')}) == 1}
            rows.append(row)
            if not (row['tables'] and row['step0_pairs'] and row['Q']):
                fVII.append((c, k))
        rep7[c] = rows
    V_ok = not fV
    verd = {
        'I_persistent_identity': 'SUPPORTED' if not fI else 'NOT_SUPPORTED',
        'II_surface_addressing': 'SUPPORTED' if not fII else 'NOT_SUPPORTED',
        'III_rigid_correspondence': 'SUPPORTED' if not fIII else 'NOT_SUPPORTED',
        'IV_receiver_label_stability': ('NOT_SUPPORTED' if fIV else ('INCONCLUSIVE' if residual else 'SUPPORTED')),
        'V_conservative_relation_validity': 'SUPPORTED' if V_ok else 'CONTRACT_FAILED',
        'VI_selective_invalidation_utility': ('NOT_RUN' if not V_ok else ('SUPPORTED' if not fVI else 'NOT_SUPPORTED')),
        'VII_cross_process_reproducibility': 'SUPPORTED' if not fVII else 'NOT_SUPPORTED'}
    res['verdicts'] = verd
    res['failures'] = {'I': fI, 'II': fII, 'III': fIII, 'IV': fIV, 'V': fV, 'VI': fVI, 'VII': fVII}
    res['original'] = {'C1_roundtrip': orig_C1, 'posed_bary': orig_bary,
                       'C1_pass_all': all(v['pass'] for v in orig_C1.values()),
                       'bary_pass_all': all(v['pass'] for v in orig_bary.values())}
    res['historical_unexplained_total'] = histIV
    res['residual_flags_total'] = residual
    res['utility'] = util
    res['repro'] = rep7
    q = lambda k: verd[k] == 'SUPPORTED'
    res['statements'] = {
        'original_wl129_contract_closed': bool(res['original']['C1_pass_all'] and res['original']['bary_pass_all']),
        'B1_Q_qualified_spatial_baseline': all(q(k) for k in ('I_persistent_identity', 'II_surface_addressing', 'III_rigid_correspondence',
                                                              'IV_receiver_label_stability', 'VII_cross_process_reproducibility')),
        'selective_validity_qualified': q('V_conservative_relation_validity'),
        'production_adoption': 'pending'}
    json.dump(res, open(out, 'w', encoding='utf8'), indent=1, default=str)
    print(json.dumps({'verdicts': verd, 'statements': res['statements'], 'failures': {k: v[:10] for k, v in res['failures'].items()}},
                     indent=1, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:4])
