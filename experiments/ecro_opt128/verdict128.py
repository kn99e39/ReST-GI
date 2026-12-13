"""WL128 verdict mapping (frozen with protocol/protocol128.json): reads the stage JSON files of a run root and applies the protocol
verdict_rules V1-V13 and the central rule mechanically. No threshold here is free: every number is the protocol's.

usage: python verdict128.py [run_root]          (default: the protocol run root, results/opt128 or the dev root)
writes <run_root>/verdicts.json
"""
import json, sys
from pathlib import Path

import common128 as CM

SUP, CON, NOT, INC, NT = 'SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_TESTED'
RANK = {NOT: 0, CON: 1, SUP: 2}
LIGHTS = ('FIX', 'H1', 'H2', 'H3')
FAM = {'R': 0, 'TT': 1, 'TRT': 2, 'TRkT': 3}


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


class Run:
    def __init__(self, root, pr):
        self.root, self.pr = Path(root), pr
        self.fx = pr['fixtures']
        self.seeds = [str(s) for s in pr['stageC']['seeds']]
        self.prim = pr['stageD']['primary_learned_arm']
        self.A = load(self.root / 'stageA' / 'stageA.json')
        self.BC = {f: load(self.root / 'stageBC' / f / 'stageBC.json') for f in self.fx}
        self.D = {f: load(self.root / 'stageD' / f / 'stageD.json') for f in self.fx}
        self.Dm = {f: load(self.root / 'stageD' / f'{f}_moved' / 'stageD.json') for f in pr['stageE']['edits']}
        self.E = {f: load(self.root / 'stageE' / f'{f}_moved' / 'stageE.json') for f in pr['stageE']['edits']}

    def smooth(self, f):
        return f != 'RSPH'                         # the one rough (GGX) fixture of the protocol

    def trained(self, f):
        b = self.BC[f]
        return b is not None and 'C_train' in b and 'C' in b

    def gc(self, f):
        return self.trained(f) and bool(self.BC[f]['G_C']['pass'])

    def B(self, f, c, a):
        return self.BC[f]['B'][c]['metrics'][a]

    def C(self, f, c, a):
        return self.BC[f]['C'][c]['metrics'][a]


def tests(r, prefix):
    t = [x for x in r.A['tests']['tests'] if x['test'].startswith(prefix)]
    return len(t) > 0 and all(x['pass'] for x in t), len(t)


def v1(r):
    if r.A is None:
        return {'label': INC, 'reason': 'Stage A missing'}
    tp = r.A['tests']['n_pass'] == r.A['tests']['n']
    fx = {f: r.A['fixtures'][f]['gate'] for f in r.fx}
    if tp and all(g['pass'] for g in fx.values()):
        lab = SUP
    elif tp and all(g['pass'] for f, g in fx.items() if f != 'RSPH') and fx['RSPH']['flux'] and fx['RSPH']['family'] and fx['RSPH']['closure']:
        lab = CON
    else:
        lab = NOT
    return {'label': lab, 'tests': f"{r.A['tests']['n_pass']}/{r.A['tests']['n']}", 'fixture_gates': fx}


def v2(r):
    if r.A is None:
        return {'label': INC, 'reason': 'Stage A missing'}
    rig, nrig = tests(r, 'rigid_')
    if any(r.BC[f] is None for f in r.fx):
        return {'label': INC, 'reason': 'Stage BC missing for ' + str([f for f in r.fx if r.BC[f] is None])}
    led = {f: all(r.BC[f]['G_B']['accounting_B2'].values()) for f in r.fx}
    agree = {f: all(r.BC[f]['G_B']['b2f_vs_oracle'].values()) for f in r.fx}
    n = sum(agree.values())
    ok = rig and all(led.values())
    lab = SUP if ok and n == len(r.fx) else (CON if ok and n >= 3 else NOT)
    spatial = {f: {c: {a: r.B(f, c, a)['bias_3.125'] for a in ('B2', 'B2f')} for c in LIGHTS} for f in r.fx}
    return {'label': lab, 'rigid_tests_pass': rig, 'rigid_tests_n': nrig, 'ledger_closes': led, 'b2f_agrees_with_oracle': agree,
            'b2f_vs_oracle_per_light': {f: r.BC[f]['G_B']['b2f_vs_oracle'] for f in r.fx},
            'closure_rel': {f: r.BC[f]['G_B']['b2_closure_rel'] for f in r.fx},
            'truncated_share': {f: r.BC[f]['G_B']['b2_truncated_share'] for f in r.fx}, 'reported_B2_B2f_bias_3.125': spatial}


def v3(r):
    va = r.pr['verdict_rules']
    a_ok, a_det = True, {}
    sm = [f for f in r.fx if r.smooth(f)]
    for f in sm:
        if not r.trained(f):
            a_ok = False; a_det[f] = 'Stage BC missing' if r.BC[f] is None else 'not trained (G_B)'; continue
        d = {}
        for s in r.seeds:
            bad = []
            for k, x in r.BC[f]['C_train'][s]['val'].items():
                if x['tau_mean_target'] < 0.02:
                    continue
                if x['pos_err_cm_w'] > 1.0 or x['ang_err_deg_w'] > 2.0 or ('face_agree_w' in x and x['face_agree_w'] < 0.95):
                    bad.append({'branch': int(k), 'pos_err_cm_w': x['pos_err_cm_w'], 'ang_err_deg_w': x['ang_err_deg_w'],
                                'face_agree_w': x.get('face_agree_w')})
            d[s] = bad
            a_ok &= not bad
        a_det[f] = d
    b_ok, b_det = True, {}
    tf = [f for f in r.fx if r.trained(f)]
    for f in tf:
        bad = []
        for s in r.seeds:
            for c in LIGHTS:
                pl = r.C(f, c, f'C3_s{s}')['place']
                for fam in ('TT', 'TRT', 'TRkT'):
                    if fam not in pl:
                        continue
                    x = pl[fam]
                    if x is None or x['disp_cm'] > 1.0 or not (0.8 <= x['spread_ratio'] <= 1.25):
                        bad.append({'seed': s, 'light': c, 'family': fam, **(x or {'missing': True})})
        b_det[f] = bad
        b_ok &= not bad
    if not tf:
        return {'label': NT, 'reason': 'no fixture trained'}
    lab = SUP if a_ok and b_ok else (CON if a_ok or b_ok else NOT)
    b4f = {f: {c: r.B(f, c, 'B4f')['bias_3.125'] for c in LIGHTS} for f in sm if r.BC[f] and 'B4f' in r.BC[f]['B']['FIX']['metrics']}
    return {'label': lab, 'a_learned_correspondence': a_ok, 'a_failures': a_det, 'b_receiver_placement': b_ok, 'b_failures': b_det,
            'reported_B4f_bias_3.125': b4f}


def v4(r):
    det, qual = {}, []
    for f in r.fx:
        if not r.BC[f]:
            continue
        sh = r.B(f, 'FIX', 'B0')['fam_share']
        if sh[2] + sh[3] < 0.10:
            continue
        qual.append(f)
        phys, learn = True, r.trained(f)
        for c in LIGHTS:
            shc = r.B(f, c, 'B0')['fam_share']
            for fam in ('TRT', 'TRkT'):
                k = FAM[fam]
                if shc[k] < 0.05:
                    continue
                x = r.B(f, c, 'B2f')['fam_rel'][k]
                phys &= x is not None and abs(x) <= 0.05
                if r.trained(f):
                    for s in r.seeds:
                        m = r.C(f, c, f'C3_s{s}')
                        learn &= m['fam_rel'][k] is not None and abs(m['fam_rel'][k]) <= 0.05 and m['fam_bias3'][k] is not None and m['fam_bias3'][k] <= 0.15
        det[f] = {'TRT_plus_TRkT_share_FIX': sh[2] + sh[3], 'physical_B2f': phys, 'learned_C3': learn if r.trained(f) else None}
    if not qual:
        return {'label': NT, 'reason': 'no fixture with TRT + TRkT >= 10 %'}
    if all(det[f]['physical_B2f'] and det[f]['learned_C3'] for f in qual):
        lab = SUP
    elif all(det[f]['physical_B2f'] for f in qual):
        lab = CON
    else:
        lab = NOT
    return {'label': lab, 'qualifying_fixtures': qual, 'per_fixture': det}


def v5(r):
    det = {}
    for f in r.fx:
        if not r.BC[f]:
            det[f] = {'ok': False, 'reason': 'Stage B missing'}; continue
        b2f = {c: r.B(f, c, 'B2f')['bias_3.125'] for c in LIGHTS}
        cand = {}
        if 'B4f' in r.BC[f]['B']['FIX']['metrics']:
            cand['B4f'] = all(r.B(f, c, 'B4f')['bias_3.125'] <= min(0.10, b2f[c]) for c in LIGHTS)
        if r.trained(f):
            cand['C3_both_seeds'] = all(r.C(f, c, f'C3_s{s}')['bias_3.125'] <= min(0.10, b2f[c]) for c in LIGHTS for s in r.seeds)
        det[f] = {'ok': any(cand.values()), 'candidates': cand, 'B2f_bias_3.125': b2f}
    ok = [f for f in r.fx if det[f]['ok']]
    lab = SUP if len(ok) == len(r.fx) else (CON if len(ok) >= 2 and 'PRISM' in ok else NOT)
    return {'label': lab, 'per_fixture': det}


def v6(r):
    g = [f for f in r.fx if r.gc(f)]
    if not g:
        return {'label': NT, 'reason': 'no fixture passed G_C'}
    det = {}
    for f in r.fx:
        if not r.BC[f]:
            continue
        d = {'b_SRC': all(r.B(f, c, 'B0a')['bias_3.125'] <= 0.10 for c in LIGHTS),
             'b_SRCF': all(r.B(f, c, 'B0af')['bias_3.125'] <= 0.10 for c in LIGHTS),
             'B0a_bias_3.125': {c: r.B(f, c, 'B0a')['bias_3.125'] for c in LIGHTS},
             'B0af_bias_3.125': {c: r.B(f, c, 'B0af')['bias_3.125'] for c in LIGHTS}}
        if r.trained(f):
            vc = lambda c, a: r.BC[f]['C'][c]['vs_capacity'][a]['bias_3.125']
            d['a_excess'] = all(vc(c, f'{p}_s{s}') <= 0.10 for c in LIGHTS for s in r.seeds for p in ('C3a', 'C3af'))
            d['excess_bias_3.125'] = {f'{p}_s{s}': {c: vc(c, f'{p}_s{s}') for c in LIGHTS} for s in r.seeds for p in ('C3a', 'C3af')}
        d['G_C'] = r.gc(f)
        det[f] = d
    a_all = all(det[f].get('a_excess', False) for f in g)
    if a_all and all(det[f]['b_SRC'] for f in g):
        lab = SUP
    elif a_all and det.get('PRISM', {}).get('b_SRCF', False) and 'PRISM' in g and any(det[f]['b_SRCF'] for f in g if f != 'PRISM'):
        lab = CON
    else:
        lab = NOT
    return {'label': lab, 'G_C_fixtures': g, 'per_fixture': det}


def v7(r):
    comps = []
    for f in r.fx:
        if not r.BC[f]:
            continue
        if 'B4f' in r.BC[f]['B']['FIX']['metrics']:
            for c in LIGHTS:
                comps.append({'fixture': f, 'light': c, 'pair': 'B3f/B4f', 'ordinary': r.B(f, c, 'B3f')['bias_1.5625'],
                              'corr': r.B(f, c, 'B4f')['bias_1.5625']})
        if r.gc(f):
            for s in r.seeds:
                for o, k in (('C2a', 'C3a'), ('C2af', 'C3af')):
                    for c in LIGHTS:
                        comps.append({'fixture': f, 'light': c, 'pair': f'{o}/{k}_s{s}', 'ordinary': r.C(f, c, f'{o}_s{s}')['bias_1.5625'],
                                      'corr': r.C(f, c, f'{k}_s{s}')['bias_1.5625']})
    if not comps:
        return {'label': NT, 'reason': 'no comparison available'}
    n = len(comps); n_corr = sum(x['corr'] < x['ordinary'] for x in comps)
    lab = SUP if n_corr == n else (NOT if (n - n_corr) > n / 2 else CON)
    return {'label': lab, 'n_comparisons': n, 'n_correspondence_lower': n_corr, 'comparisons': comps}


def v8_fixture(r, f):
    if not r.trained(f):
        return NT, 'Stage C not run (G_B)'
    gc = r.BC[f]['G_C']
    b4 = [gc['beyond_C4'][s] for s in r.seeds]
    b_ok = all(x[0] for x in b4 if x[1] > 0)
    if gc['pass'] and b_ok:
        return SUP, {'G_C': True, 'beyond_C4': b4}
    return NOT, {'G_C': gc['pass'], 'beyond_C4': b4}


def v8(r):
    per = {f: v8_fixture(r, f) for f in r.fx}
    labs = {f: x[0] for f, x in per.items()}
    if labs['PRISM'] == NT:
        lab = NT
    elif all(v == SUP for v in labs.values()):
        lab = SUP
    elif labs['PRISM'] == SUP and sum(v == SUP for f, v in labs.items() if f != 'PRISM') >= 1:
        lab = CON
    else:
        lab = NOT
    return {'label': lab, 'per_fixture': {f: {'label': x[0], 'detail': x[1]} for f, x in per.items()}}


def v9(r):
    if r.A is None:
        return {'label': INC, 'reason': 'Stage A missing'}
    null_ok, _ = tests(r, 'null_optics')
    clos = all(r.A['fixtures'][f]['gate']['closure'] for f in r.fx)
    own = {}
    for key, D in list(r.D.items()) + [(f'{f}_moved', x) for f, x in r.Dm.items()]:
        if D is None:
            continue
        own[key] = {c: v['ownership_residual_nonneg'] for c, v in D['G_D']['views'].items()}
    if any(not x for d in own.values() for x in d.values()):
        lab = NOT
    elif not own:
        lab = INC
    elif null_ok and clos:
        lab = SUP
    else:
        lab = NOT
    return {'label': lab, 'null_optics_tests': null_ok, 'ledger_closure': clos, 'ownership': own}


def v10_fixture(r, f):
    if not r.gc(f):
        return NT, 'G_C not passed'
    D = r.D[f]
    if D is None:
        return INC, 'Stage D missing'
    rl = D['G_D'].get('rendered_learned')
    if rl is None:
        return INC, D['G_D'].get('note')
    if D['G_D']['pass']:
        return SUP, rl
    if rl['all_ge_conditional'] and D['G_D']['ownership']:
        return CON, rl
    return NOT, rl


def v10(r):
    per = {f: v10_fixture(r, f) for f in r.fx}
    q = {f: x[0] for f, x in per.items() if x[0] != NT}
    if not q:
        lab = NT
    elif any(v == INC for v in q.values()):
        lab = INC
    else:
        lab = min(q.values(), key=lambda v: RANK[v])
    return {'label': lab, 'per_fixture': {f: {'label': x[0], 'detail': x[1]} for f, x in per.items()}}


def v11(r):
    ent = []
    for f in r.fx:
        if not r.gc(f) or r.D[f] is None:
            continue
        for c in r.D[f]['G_D']['qualified_views']:
            for s in r.seeds:
                x = r.D[f]['G_D']['views'][c]['arms'][f'{r.prim}_s{s}']['recv']
                if not x['resolvable'] or x['R'] is None:
                    lab = INC
                else:
                    lab = SUP if x['R'] >= 0.8 else (CON if x['R'] >= 0.5 else NOT)
                ent.append({'fixture': f, 'view': c, 'seed': s, 'label': lab, **x})
    res = [e['label'] for e in ent if e['label'] != INC]
    lab = INC if not res else min(res, key=lambda v: RANK[v])
    return {'label': lab, 'entries': ent, 'n_resolvable': len(res), 'n_entries': len(ent)}


def v12(r):
    det, ge = {}, []
    for f in r.pr['stageE']['edits']:
        e = r.E[f]
        if e is None or e.get('not_run'):
            det[f] = {'G_E': None, 'reason': 'not run (prerequisites)' if e else 'missing'}; continue
        ok = bool(e['G_E']['pass']); ge.append(ok)
        d = {'G_E': ok}
        Dm = r.Dm.get(f)
        if Dm is not None and Dm['G_D'].get('qualified_views'):
            rows = []
            for c in Dm['G_D']['qualified_views']:
                for s in r.seeds:
                    a = Dm['G_D']['views'][c]['arms']
                    Rp = a[f'{r.prim}_s{s}']['roi_pool4']['R']; Rs = a.get(f'stale:{r.prim}_s{s}', {}).get('roi_pool4', {}).get('R')
                    rows.append({'view': c, 'seed': s, 'R_primary': Rp, 'R_stale': Rs,
                                 'ok': Rp is not None and Rp >= 0.8 and (Rs is None or Rs < Rp)})
            d['moved_D'] = rows
            d['moved_D_ok'] = all(x['ok'] for x in rows)
        else:
            d['moved_D_ok'] = False; d['moved_D'] = 'missing or no qualified view'
        det[f] = d
    if not ge:
        return {'label': NT, 'per_edit': det}
    run = [f for f in det if det[f]['G_E'] is not None]
    if len(run) == len(r.pr['stageE']['edits']) and all(det[f]['G_E'] and det[f]['moved_D_ok'] for f in run):
        lab = SUP
    elif any(ge):
        lab = CON
    else:
        lab = NOT
    return {'label': lab, 'per_edit': det}


def v13(r):
    det = {}
    st_ok, ev_ok = [], []
    for f in r.fx:
        if not r.trained(f):
            continue
        n_par = max(r.BC[f]['C_train'][s]['n_params'] for s in r.seeds)
        learned_bytes = 4 * n_par
        tb = r.BC[f]['tables']
        d = {'learned_param_bytes': learned_bytes, 'C1_table_bytes': tb['C1']['bytes']}
        if 'B4f' in tb:
            d['B4f_table_bytes'] = tb['B4f']['bytes']
            d['storage_le_B4f'] = learned_bytes <= tb['B4f']['bytes']; st_ok.append(d['storage_le_B4f'])
        info = r.BC[f]['C']['FIX']['info']
        tb0 = info['B0']['seconds']
        d['seconds_FIX'] = {a: info[a]['seconds'] for a in info}
        d['eval_le_B0'] = all(info[f'C3_s{s}']['seconds'] <= tb0 for s in r.seeds); ev_ok.append(d['eval_le_B0'])
        d['training_seconds'] = {s: r.BC[f]['C_train'][s]['seconds'] for s in r.seeds}
        det[f] = d
    if not det:
        return {'label': NT, 'reason': 'no fixture trained'}
    a, b = (bool(st_ok) and all(st_ok)), all(ev_ok)
    lab = SUP if a and b else (CON if a or b else NOT)
    return {'label': lab, 'storage_le_B4f_all': a, 'eval_le_B0_all': b, 'per_fixture': det,
            'note': 'timings on the local RTX 5080 inside the chain (other processes may share the GPU); context, not an uncontended benchmark'}


def central(V):
    req = ['V1', 'V2', 'V4', 'V8', 'V9', 'V10', 'V12']
    lab = {k: V[k]['label'] for k in req}
    gaps = [k for k in req if lab[k] in (INC, NT)]
    v8p, v10p = V['V8'].get('per_fixture', {}), V['V10'].get('per_fixture', {})
    if V['V8']['label'] == NOT or V['V10']['label'] == NOT:
        c = NOT; why = 'V8 or V10 NOT_SUPPORTED'
    elif gaps:
        c = INC; why = f'required item(s) {gaps} INCONCLUSIVE / NOT_TESTED'
    elif all(lab[k] in (SUP, CON) for k in req) and all(v8p.get(f, {}).get('label') == SUP and v10p.get(f, {}).get('label') == SUP for f in ('PRISM', 'SPH')):
        c = SUP; why = 'all required >= CONDITIONALLY_SUPPORTED, V8 and V10 SUPPORTED on PRISM and SPH'
    elif all(lab[k] in (SUP, CON) for k in req):
        c = CON; why = 'all required >= CONDITIONALLY_SUPPORTED'
    else:
        c = NOT; why = f'required item(s) {[k for k in req if lab[k] == NOT]} NOT_SUPPORTED'
    partial = (V['V8']['label'] not in (SUP, CON) and any(V[k]['label'] in (SUP, CON) for k in ('V2', 'V4', 'V5')))
    return {'label': c, 'reason': why, 'required': lab, 'physical_only_partial_evidence': partial}


def main(root=None):
    pr = CM.protocol()
    r = Run(root or CM.OUT, pr)
    V = {}
    for k, fn in (('V1', v1), ('V2', v2), ('V3', v3), ('V4', v4), ('V5', v5), ('V6', v6), ('V7', v7), ('V8', v8), ('V9', v9), ('V10', v10),
                  ('V11', v11), ('V12', v12), ('V13', v13)):
        try:
            V[k] = fn(r)
        except Exception as e:                     # a missing stage input -> INCONCLUSIVE with the exact gap
            V[k] = {'label': INC, 'reason': f'{type(e).__name__}: {e}'}
    # an absent stage file (not run or crashed) is a gap in evidence, never a negative result
    gap = [f for f in r.fx if r.BC[f] is None]
    if gap:
        for k in ('V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V10', 'V11', 'V13'):
            if V[k]['label'] != INC:
                V[k] = {'label': INC, 'reason': f'Stage BC missing for {gap}', 'label_on_available_fixtures': V[k]['label'],
                        'detail': V[k]}
    V['central'] = central(V)
    out = {'protocol_sha256': CM.sha_file(CM.PROTOCOL), 'run_root': str(r.root), 'verdicts': V}
    CM.jd(out, r.root / 'verdicts.json')
    for k, v in V.items():
        print(k, v['label'])
    return out


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
