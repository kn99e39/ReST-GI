"""WL130A verdicts V1-V15 + central from analysis.json, tests.json, render / maps / resource JSON (rules: protocol130a verdict_rules).
Usage: python verdict130a.py -> verdict130a.json"""
import json, math
from pathlib import Path

import stage130a as STA

ROUGH = {'A_RSPH', 'B_RSPH', 'C4_RTSPH'}
D_SCENES = ['B_SPH', 'C2_TSPH', 'B_RSPH', 'C1_RGB', 'C3_CCHK']
B3 = ['B3_s13001', 'B3_s13002']
S_, C_, N_, I_ = 'SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE'


def jl(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf8')) if p.exists() else None


class Chk:
    def __init__(self, s):
        self.s, self.fail, self.n, self.unq = s, [], 0, []

    def le(self, val, lim, what, scaled=True):
        self.n += 1
        L = lim * (self.s if scaled else 1)
        if val is None or not (val <= L + 1e-15):
            self.fail.append({'what': what, 'value': val, 'limit': L})

    def true(self, cond, what):
        self.n += 1
        if not cond:
            self.fail.append({'what': what})


def tiered(fn):
    """Tiered rule. A verdict that reads an unqualified reference scene-view is INCONCLUSIVE (protocol reference_qualification);
    the arm-level result is kept under 'arm_result'."""
    c1 = Chk(1); fn(c1)
    if c1.n == 0 and not c1.unq:
        return {'verdict': I_, 'reason': 'no evaluable case'}
    if not c1.fail:
        r = {'verdict': S_, 'checks': c1.n}
    else:
        c2 = Chk(2); fn(c2)
        r = {'verdict': C_ if not c2.fail else N_, 'checks': c1.n, 'failures_at_1x': c1.fail[:40], 'n_fail_1x': len(c1.fail),
             'failures_at_2x': c2.fail[:40], 'n_fail_2x': len(c2.fail)}
    if c1.unq:
        return {'verdict': I_, 'reason': 'reads unqualified reference scene-views', 'unqualified': sorted(set(c1.unq)), 'arm_result': r}
    return r


def ratio_dev(ch, c):
    return abs(ch['energy_ratio'][c] - 1.0)


def main():
    pr = STA.protocol()
    out = STA.OUT
    an = jl(out / 'analysis.json')
    tests = jl(out / 'tests' / 'tests.json')
    res = jl(out / 'resource' / 'resource.json')
    V = an['views']
    scene_of = lambda k: k.split(':')[0]
    cat = STA.scenes(pr)
    views = pr['render']['views']
    is_rough = lambda sc: sc in ROUGH or (sc in cat and float(cat[sc].pl.dom.alpha) > 0)
    smooth_views = [k for k in V if not is_rough(scene_of(k))]
    rough_views = [k for k in V if is_rough(scene_of(k))]
    rep = {'protocol': pr['protocol'], 'reference_qualification': {}, 'V': {}}

    # reference qualification
    qual = {}
    for k, v in V.items():
        rq = v['reference_qualification']
        ok = True
        if 'OBJ' in rq:
            o = rq['OBJ']
            ok &= o['pool4']['bias'] <= 0.02
            ok &= all(abs(o['channels']['energy_ratio'][c] - 1) <= 0.01 + 2 * o['channels']['energy_ratio_noise'][c] for c in range(3))
        ok &= rq['WHOLE']['pool4']['bias'] <= 0.01
        qual[k] = bool(ok)
    rep['reference_qualification'] = qual
    stop = [k for k, q in qual.items() if not q and scene_of(k) in ('B_SPH', 'B_RSPH')]
    def Qc(c, k):
        """True if scene-view k is reference-qualified; otherwise it is recorded as read-but-unqualified."""
        if qual.get(k, False):
            return True
        c.unq.append(k)
        return False

    def need(c, scs):
        """Every catalogue scene in scs must have been rendered and evaluated in every view."""
        for sc in scs:
            if sc in cat:
                for v in views:
                    c.true(f'{sc}:{v}' in V, f'{sc}:{v} missing')

    def armreg(k, a, rn):
        return V[k]['arms'][a].get(rn)

    # V1
    def v1(c):
        for k, v in V.items():
            if v['regions_px']['EMIT'] < pr['eval']['min_region_px'] or not Qc(c, k):
                continue
            for a in ['B2'] + B3:
                r = armreg(k, a, 'EMIT')
                c.le(r['pool4']['bias'], 0.01, f'{k} {a} EMIT bias')
                for ch in range(3):
                    c.le(ratio_dev(r['channels'], ch), 0.01, f'{k} {a} EMIT ratio c{ch}')
    rep['V']['V1_emitter'] = tiered(v1)

    def comp_check(c, vks, tag, rtol, blim, arms):
        for k in vks:
            if not Qc(c, k):
                continue
            for a in arms:
                cp = V[k]['components'][a][tag]
                if cp['pool4'] is None:
                    continue
                c.le(cp['pool4']['bias'], blim, f'{k} {a} {tag} bias')
                for ch in range(3):
                    n = cp['channels']['energy_ratio_noise'][ch]
                    c.le(ratio_dev(cp['channels'], ch) - 2 * n, rtol, f'{k} {a} {tag} ratio c{ch}')

    rep['V']['V2_smooth_reflection'] = tiered(lambda c: comp_check(c, smooth_views, 'R', 0.05, 0.10, ['B2'] + B3))

    def v3(c):
        comp_check(c, smooth_views, 'T0', 0.05, 0.10, ['B2'] + B3)
        for k in smooth_views:
            if not Qc(c, k):
                continue
            for a in B3:
                r = armreg(k, a, 'OBJ')
                if r is None:
                    continue
                c.le(r['pool4']['bias'], 0.03, f'{k} {a} OBJ bias')
                for ch in range(3):
                    c.le(ratio_dev(r['channels'], ch) - 2 * r['channels']['energy_ratio_noise'][ch], 0.03, f'{k} {a} OBJ ratio c{ch}')
    rep['V']['V3_smooth_transmission'] = tiered(v3)
    rep['V']['V4_internal_reflection'] = tiered(lambda c: comp_check(c, smooth_views, 'IR', 0.10, 0.25, ['B2'] + B3))

    def v5(c):
        need(c, ('A_RSPH', 'B_RSPH', 'C4_RTSPH'))
        for k in rough_views:
            if not Qc(c, k):
                continue
            for a in B3:
                r = armreg(k, a, 'OBJ')
                if r is None:
                    c.true(False, f'{k} {a} OBJ region missing'); continue
                c.le(r['pool4']['bias'], 0.05, f'{k} {a} OBJ bias')
                for ch in range(3):
                    c.le(ratio_dev(r['channels'], ch) - 2 * r['channels']['energy_ratio_noise'][ch], 0.05, f'{k} {a} OBJ ratio c{ch}')
            la = V[k]['learned_attribution']['learned_camera_excursion'].get('OBJ')
            c.le(la['bias'] if la else None, 0.05, f'{k} |B4 - B2| OBJ (noise-corrected)')
        comp_check(c, rough_views, 'R', 0.08, 10.0, B3)
        comp_check(c, rough_views, 'T0', 0.08, 10.0, B3)
        comp_check(c, rough_views, 'IR', 0.15, 10.0, B3)
    rep['V']['V5_rough'] = tiered(v5)

    def v6(c):
        for k in smooth_views:
            if V[k]['regions_px']['REFR'] < pr['eval']['min_region_px'] or not Qc(c, k):
                continue
            for a in B3:
                r = V[k]['arms'][a]
                c.le(r['REFR']['pool4']['bias'], 0.03, f'{k} {a} REFR bias')
                cr = r.get('REFR_correspondence')
                c.le(None if cr is None else 1 - cr['ratio'], 0.05, f'{k} {a} 1 - correspondence ratio', scaled=False)   # ratio rule: not scaled
                for ring, x in r['rings'].items():
                    if x is not None:
                        c.le(abs(x['signed_rel']) - 2 * x['noise'], 0.05, f'{k} {a} {ring}')
    rep['V']['V6_refracted_background'] = tiered(v6)

    # V7 learned consumption
    fails = []
    for sc in sorted({scene_of(k) for k in V}):
        rj = jl(out / 'scenes' / sc / 'render.json')
        mj = jl(out / 'scenes' / sc / 'maps.json')
        if rj is None:
            fails.append(f'{sc} render.json missing'); continue
        if not rj.get('nets_unchanged', False):
            fails.append(f'{sc} networks changed during render')
        if mj is None:
            fails.append(f'{sc} maps.json missing')
        else:
            if 'nets_unchanged' in mj and not mj['nets_unchanged']:
                fails.append(f'{sc} networks changed during maps')
            md = mj.get('map_relL1_vs_B0') or {}
            for s_ in ('13001', '13002'):
                if not all(md.get(f'{kd}:C2_s{s_}', 0) > 0 for kd in ('FIX', 'BOUNCE')):
                    fails.append(f'{sc} C2_s{s_} receiver maps not distinct from the oracle maps')
        for cam, vv in rj['views'].items():
            for h, cmeta in enumerate(vv['camera']):
                for a in B3:
                    if not cmeta['invocations'].get(a, 0) > 0:
                        fails.append(f'{sc} {cam} h{h} {a} no invocation')
        for k in [x for x in V if scene_of(x) == sc]:
            for lab in ('learned_total_vs_physical', 'learned_total_vs_physical_s13002'):
                la = V[k]['learned_attribution'][lab].get('OBJ')
                if la is None or not la['relL1'] > 0:
                    fails.append(f'{k} {lab}: B3 identical to B2 on OBJ')
    rep['V']['V7_learned_consumption'] = {'verdict': S_ if not fails else N_, 'failures': fails}

    # V8 RGB source
    def v8(c):
        need(c, ('C1_RGB', 'E1_COL', 'E3_MIX'))
        for k in V:
            if scene_of(k) not in ('C1_RGB', 'E1_COL', 'E3_MIX') or not Qc(c, k):
                continue
            for a in B3:
                r = armreg(k, a, 'OBJ')
                if r is None:
                    c.true(False, f'{k} {a} OBJ region missing'); continue
                for ch in range(3):
                    c.le(ratio_dev(r['channels'], ch) - 2 * r['channels']['energy_ratio_noise'][ch], 0.03, f'{k} {a} OBJ ratio c{ch}')
                rc, r2 = armreg(k, a, 'CAUSTIC'), armreg(k, 'B2', 'CAUSTIC')
                if rc is not None and r2 is not None:
                    for ch in range(3):
                        c.le(ratio_dev(rc['channels'], ch) - ratio_dev(r2['channels'], ch), 0.01, f'{k} {a} CAUSTIC ratio c{ch} vs B2')
                for rn in ('OBJ', 'CAUSTIC'):
                    x = armreg(k, a, rn)
                    if x is not None and x['chroma'] is not None:
                        c.le(x['chroma']['chroma_L1'] - x['chroma']['floor'], 0.01, f'{k} {a} {rn} chroma')
        if 'E3_MIX' in cat:
            for v in views:
                c.true(v in an['superposition'], f'E3 superposition {v} missing')
        for cam, sp in an['superposition'].items():
            for sc in ('E3_L1', 'E3_L2', 'E3_MIX'):
                Qc(c, f'{sc}:{cam}')
            c.le(sp['reference_linearity']['WHOLE']['bias'], 0.01, f'E3 {cam} reference linearity')
            for a in B3:
                c.le(sp[a]['WHOLE']['superposed_vs_direct']['bias'], 0.01, f'E3 {cam} {a} superposed vs direct')
    rep['V']['V8_rgb_source'] = tiered(v8)

    # V9 tinted absorption
    ref_ok = True
    for key, ab in an['absorption'].items():
        for ch in range(3):
            re_ = ab['reference_QD_T0'][ch]['rel_err']
            if re_ is None or abs(re_) > 0.10:
                ref_ok = False

    def v9(c):
        need(c, ('C2_TSPH', 'C4_RTSPH', 'E4_TSPH2'))
        for tinted, clear in pr['eval']['absorption_pairs']:
            if tinted in cat:
                for v in views:
                    c.true(f'{tinted}/{clear}:{v}' in an['absorption'], f'absorption {tinted}/{clear}:{v} missing')
        for key, ab in an['absorption'].items():
            pair, cam = key.split(':')
            for sc in pair.split('/'):
                Qc(c, f'{sc}:{cam}')
            for a in B3:
                for ch in range(3):
                    re_ = ab[a][ch]['rel_err']
                    c.le(None if re_ is None else abs(re_), 0.10, f'{key} {a} sigma_eff c{ch}')
        for k in V:
            sc = scene_of(k)
            if sc not in ('C2_TSPH', 'C4_RTSPH', 'E4_TSPH2') or not Qc(c, k):
                continue
            tol = 0.05 if is_rough(sc) else 0.03
            for a in B3:
                r = armreg(k, a, 'OBJ')
                if r is None:
                    c.true(False, f'{k} {a} OBJ region missing'); continue
                for ch in range(3):
                    c.le(ratio_dev(r['channels'], ch) - 2 * r['channels']['energy_ratio_noise'][ch], tol, f'{k} {a} OBJ ratio c{ch}')
                if r['chroma'] is not None:
                    c.le(r['chroma']['chroma_L1'] - r['chroma']['floor'], 0.01, f'{k} {a} OBJ chroma')
    v9r = tiered(v9)
    if not ref_ok:
        v9r = {'verdict': I_, 'reason': 'reference sigma_eff outside +-10 %', 'arm_result': v9r}
    rep['V']['V9_tinted_absorption'] = v9r

    # V10 ownership
    f10 = []
    for tn, tv in tests['tests'].items():               # every focused test (nsplit, opt_regression, texture, multilight, qd)
        vals = [tv] if isinstance(tv, dict) and 'pass' in tv else [x for x in (tv.values() if isinstance(tv, dict) else []) if isinstance(x, dict) and 'pass' in x]
        if not vals or not all(x['pass'] for x in vals):
            f10.append(f'focused test {tn} failed or has no pass flag')
    for sc in sorted({scene_of(k) for k in V}):
        rj = jl(out / 'scenes' / sc / 'render.json')
        for cam, vv in (rj or {}).get('views', {}).items():
            if 'N_identity_vs_wl128' in vv:
                q = vv['N_identity_vs_wl128']
                if not q <= 1e-6:                 # relative to the image maximum
                    f10.append(f'{sc} {cam} N identity vs WL128 {q}')
    for k, v in V.items():
        for rn in ('EMIT', 'OBJ', 'REFR', 'CAUSTIC', 'SURR'):
            r = v['arms']['B2'].get(rn)
            if r is None:
                continue
            if r['residual_ref_minus_arm'] < -(2 * r['residual_noise'] + 0.005):
                f10.append(f'{k} {rn} residual {r["residual_ref_minus_arm"]:.4f} noise {r["residual_noise"]:.4f}')
    rep['V']['V10_ownership'] = {'verdict': S_ if not f10 else N_, 'failures': f10}

    # V11 preservation
    def v11(c):
        for k, v in V.items():
            for s, x in v['preservation_pure_room'].items():
                c.le(x, 1e-6, f'{k} seed {s} pure-room preservation', scaled=False)
            r2 = v['arms']['B2'].get('CAUSTIC')
            if r2 is None:
                continue
            for a in B3:
                b3 = ((v['arms'][a].get('CAUSTIC') or {}).get('pool4') or {}).get('bias'); b2 = (r2.get('pool4') or {}).get('bias')
                if b3 is None or b2 is None:
                    c.true(False, f'{k} {a} CAUSTIC metric missing'); continue
                c.le(b3 - max(1.5 * b2, b2 + 0.01 * c.s), 0.0, f'{k} {a} CAUSTIC vs B2', scaled=False)
    rep['V']['V11_external_preservation'] = tiered(v11)

    # V12 complete appearance
    def v12(c):
        need(c, D_SCENES)
        for k, v in V.items():
            sc = scene_of(k)
            if sc not in D_SCENES or not Qc(c, k):
                continue
            rough = is_rough(sc)
            A = v['arms']
            pb = lambda a, rn: ((A[a].get(rn) or {}).get('pool4') or {}).get('bias')
            for a in B3:
                g = lambda rn: pb(a, rn)
                if g('OBJ') is None or g('SURR') is None or pb('B2', 'SURR') is None:
                    c.true(False, f'{k} {a} OBJ / SURR metric missing'); continue
                if A[a].get('EMIT'):
                    c.le(g('EMIT'), 0.01, f'{k} {a} EMIT')
                c.le(g('OBJ'), 0.05 if rough else 0.03, f'{k} {a} OBJ')
                if A[a].get('REFR'):
                    c.le(g('REFR'), 0.06 if rough else 0.03, f'{k} {a} REFR')
                b2c = pb('B2', 'CAUSTIC')
                if b2c is not None and g('CAUSTIC') is not None:
                    c.le(g('CAUSTIC') - max(1.5 * b2c, b2c + 0.01 * c.s), 0.0, f'{k} {a} CAUSTIC vs B2', scaled=False)
                b2s = pb('B2', 'SURR')
                c.le(g('SURR') - b2s, 0.005, f'{k} {a} SURR vs B2')
                b1 = 'B1_s' + a.split('_s')[1]
                c.le(A[a]['WHOLE']['pool4']['bias'] - A[b1]['WHOLE']['pool4']['bias'], 0.0, f'{k} {a} WHOLE vs original', scaled=False)
                c.le(g('OBJ') - 0.25 * pb(b1, 'OBJ'), 0.0, f'{k} {a} OBJ vs 0.25 original', scaled=False)   # ratio rule: not scaled
    rep['V']['V12_complete_appearance'] = tiered(v12)

    t0_of = {t1: t0 for t0, t1 in pr['eval']['edit_pairs']}

    def edit_rule(c, keys):
        for key in keys:
            if key.split(':')[0] not in cat:
                continue
            e = an['edits'].get(key)
            if e is None:
                c.true(False, f'{key} missing'); continue
            t1s, cam = key.split(':')
            Qc(c, key); Qc(c, f'{t0_of[t1s]}:{cam}')
            for rn in ('CHANGED_OBJECT', 'CHANGED_RECEIVERS'):
                r = e.get(rn)
                if r is None:
                    continue
                for a in B3:
                    gb = lambda x: (x or {}).get('bias')
                    t1, st, t0 = gb(r[a]['T1']), gb(r[a]['stale_T0_frame']), gb(r[a]['T0_same_region'])
                    if None in (t1, st, t0):
                        c.true(False, f'{key} {rn} {a} metric missing (no full 4 x 4 cell)'); continue
                    c.le(t1 - 0.5 * st, 0.0, f'{key} {rn} {a} T1 vs stale', scaled=False)
                    c.le(t1 - max(1.5 * t0, t0 + 0.01 * c.s), 0.0, f'{key} {rn} {a} T1 vs T0', scaled=False)
    rep['V']['V13_color_edit_reuse'] = tiered(lambda c: edit_rule(c, [f'{s}:{v}' for s in ('E1_COL', 'E3_MIX', 'E4_TSPH2') for v in views]))
    rep['V']['V14_geometry_edit_reuse'] = tiered(lambda c: edit_rule(c, [f'E2_MOV:{v}' for v in views]))

    # V15 economics
    v15 = {'verdict': I_}
    if res is not None:
        sm = res['cases'].get('B_SPH')
        exact = sm is not None and 'max_abs_diff' in sm and all(d <= 1e-9 * sm['max_abs_value'][a] for a, d in sm['max_abs_diff'].items())
        speed = sm is not None and sm.get('speedup', 0) >= 1.5
        cost = {}
        for name, case in res['cases'].items():
            t = case['timings']
            cost[name] = {a: t[f'camera_side_{a}']['seconds'] / t['camera_side_B2']['seconds'] for a in B3}
        within = all(x <= 3.0 for d in cost.values() for x in d.values())
        v15 = {'verdict': (S_ if within else C_) if (exact and speed) else N_, 'shared_chain_exact': exact, 'speedup': sm['speedup'] if sm else None,
               'learned_over_physical_camera_side': cost}
    rep['V']['V15_economics'] = v15

    vv = {k.split('_')[0]: x['verdict'] for k, x in rep['V'].items()}
    core = all(vv[k] == S_ for k in ('V1', 'V7', 'V10', 'V11'))
    rest = [vv[f'V{i}'] for i in range(2, 15) if i not in (7, 10, 11)]
    if stop:
        central = I_
    elif all(vv[f'V{i}'] == S_ for i in range(1, 13)) and vv['V13'] in (S_, C_) and vv['V14'] in (S_, C_):
        central = S_
    elif core and all(x in (S_, C_) for x in rest):
        central = C_
    elif core and vv['V3'] in (S_, C_) and vv['V12'] in (S_, C_) and any(x not in (S_, C_) for x in rest):
        central = 'PARTIALLY_SUPPORTED'
    else:
        central = N_
    # diagnostics (reported, not gated): exit classification agreement torch (ownership) vs Dr.Jit (native continuation)
    dg = {}
    for sc in sorted({scene_of(k) for k in V}):
        rj = jl(out / 'scenes' / sc / 'render.json') or {}
        for cam, vv_ in rj.get('views', {}).items():
            dg[f'{sc}:{cam}'] = min(cm['diag']['class_agree_torch_drjit'] for cm in vv_['camera'])
    rep['diagnostics'] = {'exit_class_agreement_min_per_view': dg, 'exit_class_agreement_min': min(dg.values()) if dg else None}
    rep['summary'] = vv
    rep['central'] = central
    rep['stop'] = stop
    STA.CM.jd(rep, out / 'verdict130a.json')
    print(json.dumps({'central': central, **vv}))


if __name__ == '__main__':
    main()
