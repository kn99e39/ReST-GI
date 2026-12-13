"""WL130 verdicts V1-V13 and the central verdict, computed mechanically from the stage JSONs under the frozen protocol130 rules."""
import json, os

import common130 as CM

FIX = ['SLAB', 'PRISM', 'SPH', 'RSPH']
SUP, CON, NOT, INC, NT = 'SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_TESTED'


def rd(*p):
    f = CM.OUT.joinpath(*p)
    return json.loads(f.read_text()) if f.exists() else None


def tests_pass(A, prefixes):
    ts = [t for t in A['tests']['tests'] if any(t['test'].startswith(p) for p in prefixes)]
    return bool(ts) and all(t['pass'] for t in ts), len(ts)


def main():
    pr = CM.protocol()
    A = rd('stageA', 'stageA.json')
    B = {f: rd('stageB', f, 'stageB.json') for f in FIX}
    T = rd('stageT', 'stageT.json')
    C = {f: rd('stageC', f, 'stageC.json') for f in FIX}
    D = {f: rd('stageD', f, 'stageD.json') for f in FIX}
    E = {f: rd('stageE', f + '_moved', 'stageE.json') for f in FIX}
    DE = {f: rd('stageD', f + '_moved', 'stageD.json') for f in FIX}
    seeds = pr['stageT']['seeds']
    rough = {'SLAB': False, 'PRISM': False, 'SPH': False, 'RSPH': True}
    gate_c = pr['stageC']['gate']
    V, why = {}, {}

    gB = {f: bool(B[f] and B[f]['G_B']['pass']) for f in FIX}
    equiv = {f: bool(B[f]) and all(B[f]['G_B']['equivalence_B4_B0'].values()) for f in FIX}
    bounce = {f: bool(B[f]) and all(B[f]['G_B']['bounce_B4'].values()) for f in FIX}
    closure = {f: bool(B[f]) and all(B[f]['G_B']['closure'].values()) for f in FIX}
    bref = bool(A) and all(A['G_A']['bounce_reference'].values())
    ran_c = {f: bool(C[f]) and not C[f].get('not_run', False) for f in FIX}

    # V1
    if all(equiv.values()) and all(bounce.values()) and bref:
        V['V1'] = SUP
    elif all(equiv.values()) and sum(bounce.values()) >= 3:
        V['V1'] = CON
    else:
        V['V1'] = NOT
    why['V1'] = {'equivalence': equiv, 'bounce_B4': bounce, 'bounce_reference_qualified': bref}

    # V2
    t2, n2 = tests_pass(A, ('side', 'snell_', 'tir_', 'wl128:port_side', 'wl128:snell', 'wl128:tir', 'wl128:fresnel')) if A else (False, 0)
    V['V2'] = SUP if t2 and all(gB.values()) else (CON if t2 and gB['PRISM'] and gB['RSPH'] else NOT)
    why['V2'] = {'side_medium_snell_tir_tests': t2, 'n_tests': n2, 'G_B': gB}

    # V3
    gt = (T or {}).get('G_T', {})
    sm = all(gt.get(f'SMOOTH:{s}', False) for s in seeds); ro = all(gt.get(f'ROUGH:{s}', False) for s in seeds)
    V['V3'] = SUP if sm and ro else (CON if sm else NOT)
    why['V3'] = {'G_T': gt}

    # V4
    t4, n4 = tests_pass(A, ('chord_', 'rigid_', 'wl128:rigid')) if A else (False, 0)
    V['V4'] = SUP if t4 and all(gB.values()) else (CON if t4 and sum(gB.values()) >= 3 else NOT)
    why['V4'] = {'chord_beer_rigid_tests': t4, 'n_tests': n4, 'G_B': gB}

    # V5
    V['V5'] = SUP if all(gB.values()) else (CON if gB['PRISM'] and gB['RSPH'] else NOT)
    why['V5'] = {'G_B': gB, 'closure': closure}

    # V6
    ordok = {f: all(all(C[f]['G_C'][f'C2_s{s}']['orders'].values()) for s in seeds) for f in FIX if ran_c[f]}
    if not ordok:
        V['V6'] = NT
    elif len(ordok) == 4 and all(ordok.values()):
        V['V6'] = SUP
    elif ordok.get('PRISM') and sum(ordok.values()) >= 2:
        V['V6'] = CON
    else:
        V['V6'] = NOT
    why['V6'] = {'orders_both_seeds': ordok, 'stageC_ran': ran_c}

    # V7
    v7 = {}
    for f in FIX:
        if not ran_c[f]:
            continue
        g = gate_c['rough' if rough[f] else 'smooth']
        cfs = ['BEAM_A', 'BEAM_B'] + (['TIR_P', 'TIR_M'] if f == 'PRISM' else [])
        acc = all(C[f]['C'][c]['metrics'][f'C2_s{s}']['bias_3.125'] <= g['bias3'] for c in cfs for s in seeds)
        sep = all(C[f]['beam_separation'][f'C2_s{s}']['err'] <= 0.10 for s in seeds)
        v7[f] = {'accuracy': acc, 'separation': sep, 'ok': acc and sep}
    ok7 = {f: v['ok'] for f, v in v7.items()}
    if not ok7:
        V['V7'] = NT
    elif all(ok7.values()) and len(ok7) == sum(ran_c.values()):
        V['V7'] = SUP
    elif ok7.get('PRISM') and sum(ok7.values()) >= 2:
        V['V7'] = CON
    else:
        V['V7'] = NOT
    why['V7'] = v7

    # V8
    v8 = {}
    for f, cfs in (('PRISM', ['FIX', 'TIR_P', 'TIR_M']), ('RSPH', ['FIX', 'H1', 'H2', 'H3'])):
        if not ran_c[f]:
            continue
        g = gate_c['rough' if rough[f] else 'smooth']
        ok = True
        rows = {}
        for c in cfs:
            sh = C[f]['C'][c]['B0_share']
            for s in seeds:
                m = C[f]['C'][c]['metrics'][f'C2_s{s}']
                fam = all(m['fam_bias3'][k] is None or sh[k] < 0.05 or m['fam_bias3'][k] <= g['fam_bias3'] for k in (2, 3))
                tir = m.get('tir_rel') is None or abs(m['tir_rel']) <= 0.05
                rows[f'{c}:C2_s{s}'] = {'fam_bias3_TRT_TRkT': [m['fam_bias3'][2], m['fam_bias3'][3]], 'tir_share': m.get('tir_share'),
                                        'tir_rel': m.get('tir_rel'), 'ok': fam and tir}
                ok = ok and fam and tir
        v8[f] = {'ok': ok, 'rows': rows}
    if not v8:
        V['V8'] = NT
    elif v8.get('PRISM', {}).get('ok') and v8.get('RSPH', {}).get('ok'):
        V['V8'] = SUP
    elif v8.get('PRISM', {}).get('ok'):
        V['V8'] = CON
    else:
        V['V8'] = NOT
    why['V8'] = v8

    # V9
    op = bool(A) and A['opaque_regression']['pass']
    V['V9'] = SUP if op else NOT
    why['V9'] = {'opaque_regression_pass': op, 'scope': 'WL126D regression group (stageA.json opaque_regression.json)'}

    # V10
    v10 = {}
    for f in FIX:
        if not ran_c[f]:
            continue
        g = gate_c['rough' if rough[f] else 'smooth']
        rows = {}
        for c in ('FIX', 'H1', 'H2', 'H3'):
            m = C[f]['C'][c]['metrics']
            c2 = max(m[f'C2_s{s}']['bias_3.125'] for s in seeds)
            c3 = min(m[f'C3_s{s}']['bias_3.125'] for s in (12801, 12802))
            rows[c] = {'C2_worse_seed': c2, 'C3_better_seed': c3, 'ok': c2 <= max(1.25 * c3, g['bias3'])}
        v10[f] = {'ok': all(r['ok'] for r in rows.values()), 'rows': rows}
    ok10 = {f: v['ok'] for f, v in v10.items()}
    if not ok10:
        V['V10'] = NT
    elif all(ok10.values()) and len(ok10) == sum(ran_c.values()):
        V['V10'] = SUP
    elif ok10.get('PRISM') and sum(ok10.values()) >= 2:
        V['V10'] = CON
    else:
        V['V10'] = NOT
    why['V10'] = v10

    # V11
    gd = {f: D[f]['G_D'] for f in FIX if D[f] and not D[f].get('not_run') and D[f].get('learned_qualified')}
    if not gd:
        V['V11'] = NT
    else:
        pss = {f: bool(g['pass']) for f, g in gd.items()}
        cond = {f: all(g.get(fr, {}).get('conditional', False) and g.get(fr, {}).get('ownership', False) for fr in ('frame', 'frame+BOUNCE'))
                for f, g in gd.items()}
        if len(pss) == 4 and all(pss.values()):
            V['V11'] = SUP
        elif all(cond.values()) or (pss.get('PRISM') and pss.get('RSPH')):
            V['V11'] = CON
        else:
            V['V11'] = NOT
    why['V11'] = {f: {k: v for k, v in g.items() if k != 'views'} for f, g in gd.items()}

    # V12
    ran_e = {f: bool(E[f]) and not E[f].get('not_run', False) for f in FIX}
    ge = {f: bool(E[f]['G_E']['pass']) for f in FIX if ran_e[f]}
    rend = {}
    for f in ('PRISM', 'SLAB'):
        dj = DE.get(f)
        if not dj or dj.get('not_run') or not dj.get('learned_qualified'):
            rend[f] = False; continue
        ok = True
        nq = 0
        for cam, v in dj['views'].items():
            for fr in ('frame', 'frame+BOUNCE'):
                if not dj['G_D']['views'][cam][fr]['roi_ok']:
                    continue
                nq += 1
                suf = '' if fr == 'frame' else '+BOUNCE'
                for s in seeds:
                    a = v[fr]['arms'].get(f'C2_s{s}{suf}')
                    st = v[fr]['arms'].get(f'stale:C2_s{s}')
                    R = a and a['recovery']['frame_roi_pool4']['R']
                    ok = ok and R is not None and R >= pr['stageD']['gate']['recovery_pass']
                    if fr == 'frame' and st is not None:
                        ok = ok and st['frame_roi_pool4']['bias'] > a['frame_roi_pool4']['bias']
        rend[f] = ok and nq > 0
    if not ge:
        V['V12'] = NT
    elif len(ge) == 4 and all(ge.values()) and rend['PRISM'] and rend['SLAB']:
        V['V12'] = SUP
    elif ge.get('PRISM') or ge.get('SLAB'):
        V['V12'] = CON
    else:
        V['V12'] = NOT
    why['V12'] = {'G_E': ge, 'ran': ran_e, 'moved_render_recovery': rend}

    # V13
    bench = (rd('stageR', 'stageR.json') or {}).get('bench', {})
    v13 = {}
    if bench and ran_c:
        try:
            import torch, learn128 as L8
            p3 = {r: sum(p.numel() for p in L8.Net(r).parameters()) for r in (False, True)}
        except Exception:
            p3 = None
        p2 = bench['params']
        par = p3 is not None and p2['SMOOTH'] <= p3[False] and p2['ROUGH'] <= p3[True]
        tim = all(bench[f]['compose_learn_s_no_receivers'] <= 2 * bench[f]['compose_phys_s_no_receivers'] for f in FIX if f in bench)
        v13 = {'params_C2': p2, 'params_C3': p3, 'params_ok': par, 'time_ok': tim,
               'compose_s': {f: (bench[f]['compose_phys_s_no_receivers'], bench[f]['compose_learn_s_no_receivers']) for f in FIX if f in bench}}
        V['V13'] = SUP if par and tim else (CON if par or tim else NOT)
    else:
        V['V13'] = NT
    why['V13'] = v13

    req = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V8', 'V9', 'V11', 'V12']
    lab = [V[k] for k in req]
    if NOT in lab:
        central = NOT
    elif INC in lab or NT in lab:
        central = INC
    elif all(x == SUP for x in lab):
        central = SUP
    else:
        central = CON
    out = {'env': CM.env(), 'protocol': pr['protocol'], 'verdicts': V, 'central': central, 'required': req, 'evidence': why}
    CM.jd(out, CM.OUT / 'verdict130.json')
    for k in sorted(V, key=lambda x: int(x[1:])):
        print(k, V[k])
    print('central', central)


if __name__ == '__main__':
    main()
    import sys
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
