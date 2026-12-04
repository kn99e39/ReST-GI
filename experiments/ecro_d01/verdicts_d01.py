"""WL119A (D01) final scoped verdicts: a deterministic mapping of the stage decision files onto the Amendment 1 verdict list and the
brief's eleven categories (protocol/d01.json verdict_mapping; frozen with this file before any evidence). Run after the chain, also when
it stopped at a gate (later stages are then NOT_RUN).
  python verdicts_d01.py ROOT   -> ROOT/verdicts.json
Labels: SUPPORTED, CONDITIONAL, NOT SUPPORTED, INCONCLUSIVE, NOT EVALUABLE, NOT_RUN."""
import json, sys
from pathlib import Path

ROUGH = ('R_V0', 'R_V1')
C2_CONVERGED = 0.98      # a fit is converged when its last 1,000-step mean loss is >= 0.98 x the previous 1,000-step mean
D_FIELD_TOL = 0.10       # = analyzeC_d01.DR['field_tol']: a training-fit error above it marks a fit-limited (not generalisation-limited) seed


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def roi_status(M, k):
    """Per ROI of one fixture / view: ok (reference qualified, Q qualified), fail (reference qualified, Q not) or unref."""
    return {roi: ('unref' if not x['ref_qualified'] else ('ok' if x['Q_qualified'] else 'fail')) for roi, x in M['fixtures'][k]['rois'].items()}


def target(A, M, keep, rois=None):
    res = {'fail': [], 'unref': [], 'identity_fail': [], 'checked': 0}
    for k in A['Q_qualified']:
        if not keep(k):
            continue
        if not A['accounting_identity_ok'][k]:
            res['identity_fail'].append(k)
        for roi, st in roi_status(M, k).items():
            if rois and roi not in rois:
                continue
            res['checked'] += 1
            if st != 'ok':
                res[st].append(f'{k}/{roi}')
    return res


def smooth_rough_verdict(sm, rg, extra_ok=True):
    """NOT SUPPORTED if a smooth comparison with a qualified reference fails; INCONCLUSIVE if a smooth reference is not qualified (or
    extra_ok fails); CONDITIONAL if only rough fails or is not evaluable; SUPPORTED otherwise."""
    if sm['fail'] or sm['identity_fail']:
        return 'NOT SUPPORTED'
    if sm['unref'] or not extra_ok:
        return 'INCONCLUSIVE'
    if rg['checked'] and (rg['fail'] or rg['identity_fail'] or rg['unref']):
        return 'CONDITIONAL'
    return 'SUPPORTED'


def c1_level(C1, roi):
    """C1 verdict of the S fixture on one ROI under the selected layout (the SPR values when no layout was admitted)."""
    lay = C1['decisions']['layout'] or 'spr'
    x = C1['fixtures']['S']['rois'].get(roi, {}).get(lay)
    return (x or {}).get('verdict'), lay


def label_of(v):
    return {'ADEQUATE': 'SUPPORTED', 'INADEQUATE': 'NOT SUPPORTED', 'PRECISION_LIMITED': 'INCONCLUSIVE'}.get(v, 'NOT EVALUABLE')


def seeds_label(n_pass, n):
    return 'SUPPORTED' if n and n_pass == n else ('CONDITIONAL' if n_pass else 'NOT SUPPORTED')


def main(root):
    root = Path(root)
    A = load(root / 'A' / 'stageA_decisions.json'); M = load(root / 'A' / 'stageA_metrics.json')
    BR = load(root / 'B' / 'tests_rough_bsdf.json'); BS = load(root / 'B' / 'xdt_smooth_tests' / 'tests_dielectric_bsdf.json')
    C1 = load(root / 'C' / 'stageC1.json'); C2 = load(root / 'C2F' / 'stageC2.json')
    D = load(root / 'D' / 'stageD.json'); E = load(root / 'E' / 'stageE.json')
    stops = {p.name: p.read_text().strip() for p in sorted(root.glob('STOP_*'))}
    V, Bc, lim = {}, {}, {}
    smooth, rough = (lambda k: k not in ROUGH), (lambda k: k in ROUGH)

    # ---------------------------------------------------------------- 1 complete physical target construction (+ physical estimator coverage)
    sm, rg = target(A, M, smooth), target(A, M, rough)
    null_ok = all(A['null_interface_total_invariant'].values())
    V['complete_physical_target_construction'] = {
        'verdict': smooth_rough_verdict(sm, rg, null_ok), 'smooth': sm, 'rough': rg, 'null_interface_total_invariant': null_ok,
        'rule': 'Q vs the qualified Mitsuba reference on every fixture / view / ROI with the accounting identity; index-matched null total '
                'invariant (reference validity)'}
    # ---------------------------------------------------------------- 2 physical LOW
    b_ok = all(A['B_emulation_ok'].values())
    v = V['complete_physical_target_construction']['verdict']
    dep = (M or {}).get('deployable_LOW', {})
    V['physical_LOW'] = {
        'verdict': v if (b_ok or v != 'SUPPORTED') else 'CONDITIONAL', 'offline': v, 'B_emulation_ok_everywhere': b_ok,
        'deployable_descriptive': {k: dep[k]['block_rel_std_median'] for k in sorted(dep) if k.startswith('S_') and k.endswith('_LOW_all')},
        'rule': 'offline LOW is a bucket of the qualified complete estimator (accounting identity; B vs its Bcov tag checks a tag subset); '
                'deployable LOW is descriptive (no runtime claim)'}
    # ---------------------------------------------------------------- 3 interface and event ownership
    ac = A['address_consistent']
    sm_keys = [k for k in ac if smooth(k)]
    bad = [k for k in sm_keys if not ac[k]['R1']]
    idf = [k for k in sm_keys if not A['accounting_identity_ok'][k]]
    tv = V['complete_physical_target_construction']['verdict']
    own = 'INCONCLUSIVE' if tv in ('NOT SUPPORTED', 'INCONCLUSIVE') else ('NOT SUPPORTED' if (bad or idf) else 'SUPPORTED')
    V['interface_event_ownership'] = {
        'verdict': own, 'scope': 'smooth dielectric under R1', 'R1_not_address_consistent_smooth': bad, 'identity_fail_smooth': idf,
        'rough_R1_address_consistent': {k: ac[k]['R1'] for k in ac if rough(k)},
        'rough_R1x_address_consistent': {k: ac[k]['R1x'] for k in ac if rough(k)},
        'R0_address_consistent (historical baseline)': {k: ac[k]['R0'] for k in ac},
        'null_interface_R1_ownership_shift_flag': A['null_interface_R1_ownership_shift_flag'],
        'rule': 'R1 address-consistent (class 3 / HIGH <= addr_c3_max) on every smooth fixture / ROI with the identity -> SUPPORTED for '
                'smooth under R1; INCONCLUSIVE when the complete estimator itself is not supported; rough and null shift reported'}
    # ---------------------------------------------------------------- 4 existing HIGH output representation
    if C1 is None:
        V['existing_HIGH_output_representation'] = {'verdict': 'NOT_RUN', 'stops': stops}
    else:
        d = C1['decisions']; R = C1['rules']
        S, O = C1['fixtures']['S']['rois']['receiver'], C1['fixtures']['O']['rois']['receiver']

        def acc(lab):
            e, o = S[lab], O[lab]
            lim_ = max(R['tol'], o['eps'] + R['parity'])
            return {'eps': e['eps'], 'se': e['se'], 'limit': lim_, 'beyond_limit_2se': bool(e['eps'] - 2 * e['se'] > lim_),
                    'precision_ok': bool(e['se'] <= R['se_max'])}
        parts = {lab: acc(lab) for lab in ('coarse', 'spr', 'refined')}
        if d['layout'] == 'coarse':
            v = 'SUPPORTED'
        elif d['layout'] == 'spr':
            v = 'CONDITIONAL'
        else:
            p = parts['spr']
            v = 'NOT SUPPORTED' if (p['beyond_limit_2se'] or (p['precision_ok'] and p['eps'] > p['limit'])) else 'INCONCLUSIVE'
        V['existing_HIGH_output_representation'] = {
            'verdict': v, 'layout': d['layout'], 'coarse_ECRO_layout': ('within parity' if d['layout'] == 'coarse' else
                                                                        ('beyond parity by more than 2 SE' if parts['coarse']['beyond_limit_2se'] else 'not within parity')),
            'receiver': parts, 'C1_boundary': d['C1_boundary'], 'glass_surface_table_verdicts': {k: d[f'glass_surface_table_verdict_{k}'] for k in ('coarse', 'spr', 'refined')},
            'rule': 'layout coarse -> SUPPORTED; spr -> CONDITIONAL (with SPR; the coarse ECRO layout is not within parity); none -> NOT '
                    'SUPPORTED if SPR is beyond the parity limit (by 2 SE, or at the required precision), else INCONCLUSIVE (precision)'}
        lim['C1_precision_limited'] = [f'{fx}/{roi}/{lab}' for fx in ('S', 'O') for roi, x in C1['fixtures'][fx]['rois'].items()
                                       for lab in ('coarse', 'spr', 'refined') if isinstance(x.get(lab), dict) and x[lab].get('verdict') == 'PRECISION_LIMITED']
    # ---------------------------------------------------------------- 5 existing factorization + source encoding
    if C2 is None:
        V['existing_factorization_and_source_encoding'] = {'verdict': 'NOT_RUN', 'stops': stops}
    else:
        d = C2['decisions']; conv = C2.get('fit_convergence', {}); sdbl = C2.get('step_doubling', {})
        nconv = [k for k, r in conv.items() if r is None or r < C2_CONVERGED]
        still = [k for k, x in sdbl.items() if x.get('still_improving')]
        if not d['O_full_ok']:
            v = 'NOT SUPPORTED'
        elif d['S_full_ok'] and d.get('image_full_S_ok'):
            v = 'SUPPORTED'
        elif d.get('EXC_admitted') and d.get('image_exc_S_ok'):
            v = 'CONDITIONAL'
        else:
            v = 'NOT SUPPORTED'
        # only a fit whose rule failed can make a negative verdict INCONCLUSIVE: O full (when O failed); S full (when O passed and S
        # failed); S exc (when EXC was fitted and not admitted, since CONDITIONAL might then be reachable). Not converged = the last /
        # previous 1,000-step loss ratio < C2_CONVERGED, or the step-doubling control still improving (> 10 % per doubling). A failure
        # of the image check alone, or an unconverged fit that passed, cannot.
        unconv = lambda fix, var: any(k.startswith(f'fit_{fix}_{var}_') for k in nconv) or f'{fix}_{var}' in still
        exc_failed = bool((C2.get('fits', {}).get('S_exc', {}).get('all') or {}).get('heldout') is not None and not d.get('EXC_admitted'))
        failing_unconverged = v == 'NOT SUPPORTED' and (
            (not d['O_full_ok'] and unconv('O', 'full'))
            or (d['O_full_ok'] and d['S_full_ok'] is False and (unconv('S', 'full') or (exc_failed and unconv('S', 'exc')))))
        if failing_unconverged:
            v = 'INCONCLUSIVE'
        sel = {'layout': d['layout'], 'C2_admits_D': d['C2_admits_D'], 'C2_boundary': d.get('C2_boundary')}
        if d['layout'] == 'spr':
            sel.update({k: d.get(k) for k in ('Ss_full_ok', 'Os_full_ok', 'image_spr_S_ok', 'image_spr_O_ok', 'boundary_two_extensions')})
        V['existing_factorization_and_source_encoding'] = {
            'verdict': v, 'source_encoding': d.get('source_encoding', 'NOT_RUN'), 'decisions': d, 'fits_not_converged': nconv,
            'step_doubling': sdbl, 'fits_still_improving_per_step_doubling': still,
            'factorization_on_selected_layout': sel,
            'rule': 'on the existing ECRO layout: O_full_ok and S_full_ok and the S image check -> SUPPORTED; EXC admitted with its image check '
                    '-> CONDITIONAL; otherwise NOT SUPPORTED; a negative verdict whose failing fit (O full; S full when O passed; S exc '
                    f'when EXC was fitted and not admitted) is not converged (last / previous 1,000-step loss < {C2_CONVERGED}, or the '
                    'step-doubling control: the seed-1 held-out error at the full step budget below 0.90 x the same seed\'s error at half '
                    'the steps on a rule region, i.e. still improving by more than 10 % per doubling) -> INCONCLUSIVE; source encoding by '
                    'its own rule; the SPR-layout fit (when C1 selected SPR) '
                    'decides Stage D admission and is reported with it'}
        lim['C2_fits_not_converged'] = nconv
        lim['C2_fits_still_improving_per_step_doubling'] = still
    # ---------------------------------------------------------------- 6 learned dielectric HIGH
    if D is None:
        adm = None
        if C2 is not None:
            dd = C2['decisions']
            adm = {'C1_layout': dd.get('layout'), 'C2_admits_D': dd.get('C2_admits_D'), 'C2_boundary': dd.get('C2_boundary'),
                   'fits_still_improving_per_step_doubling': [k for k, x in C2.get('step_doubling', {}).items() if x.get('still_improving')]}
        V['learned_dielectric_HIGH'] = {'verdict': 'NOT_RUN', 'stops': stops, 'admission': adm}
    else:
        seeds = D['seeds']
        fitlim = {t: bool((x.get('trainhq') or {}).get('any/all') is not None and x['trainhq']['any/all'] > D_FIELD_TOL)
                  for t, x in seeds.items() if 'criteria' in x}
        V['learned_dielectric_HIGH'] = {'verdict': D['decisions']['learned_HIGH'], 'pass_seeds': D['decisions']['pass_seeds'],
                                        'criteria': {t: x.get('criteria') for t, x in seeds.items()},
                                        'fit_limited_seeds (training-fit error > field_tol)': fitlim}
        lim['D_fit_limited_seeds'] = [t for t, f in fitlim.items() if f]
        lim['D_generalisation_limited_seeds'] = [t for t, x in seeds.items() if 'criteria' in x and not fitlim.get(t) and not
                                                 (x['criteria']['geometry_generalization'] and x['criteria']['source_generalization'])]
    # ---------------------------------------------------------------- 7 dynamic frozen-weight reuse
    if E is None or not E.get('decisions'):
        V['dynamic_frozen_weight_reuse'] = {'verdict': 'NOT_RUN', 'stops': stops, 'status': (E or {}).get('status')}
    else:
        V['dynamic_frozen_weight_reuse'] = {'verdict': E['verdict'], 'per_tag': {t: {k: x[k] for k in ('criteria', 'dH_slope', 'dH_corr', 'stale_ratio_median', 'pass')}
                                                                                 for t, x in E['decisions'].items()}}
    # ---------------------------------------------------------------- 8 runtime viability
    rt = {}
    for t in ((D or {}).get('decisions', {}).get('E_tags') or []):
        ex = load(root / 'D' / f'exportE_{t}.json')
        if ex:
            rt[t] = {k: ex.get(k) for k in ('timing_median', 'peak_mem_mib', 'params', 'state_bytes_per_frame')}
    V['runtime_viability'] = {'verdict': 'NOT EVALUABLE', 'descriptive': rt,
                              'rule': 'D01 sets no runtime target; generator / application time, parameters, state bytes and peak memory are descriptive'}

    # ================================================================ the brief's eleven categories
    Bc['physical_estimator_coverage'] = dict(V['complete_physical_target_construction'], missing_from_original_B_receiver={
        k: M['fixtures'][k]['rois']['receiver'].get('missing_share_of_P') for k in M['fixtures'] if 'receiver' in M['fixtures'][k]['rois']})
    csm, crg = target(A, M, smooth, {'object'}), target(A, M, rough, {'object'})
    Bc['camera_side_dielectric_correctness'] = {'verdict': smooth_rough_verdict(csm, crg), 'smooth': csm, 'rough': crg,
                                                'rule': 'object ROI (camera sees the object first): Q vs the qualified reference'}
    sm_ok, rg_ok = bool(BS and BS.get('ok')), bool(BR and BR.get('ok'))
    v = ('NOT SUPPORTED' if not sm_ok or not null_ok else ('CONDITIONAL' if not rg_ok else 'SUPPORTED'))
    Bc['dielectric_interface_semantics'] = {'verdict': v, 'smooth_bsdf_stack_tests_ok': sm_ok, 'rough_bsdf_tests_ok': rg_ok,
                                            'null_interface_total_invariant': null_ok}
    Bc['LOW_HIGH_ownership_compatibility'] = V['interface_event_ownership']
    Bc['physical_representation_adequacy'] = V['existing_HIGH_output_representation']
    if C1 is None:
        Bc['transmitted_indirect_illumination'] = {'verdict': 'NOT_RUN', 'stops': stops}
        Bc['caustic_representation'] = {'verdict': 'NOT_RUN', 'stops': stops,
                                        'direct_caustic_LOW_physical_estimator': smooth_rough_verdict(*[target(A, M, f, {'floor_caustic'}) for f in (smooth, rough)])}
    else:
        orc = {roi: c1_level(C1, roi)[0] for roi in ('receiver', 'floor_near')}
        olab = ('SUPPORTED' if all(v == 'ADEQUATE' for v in orc.values()) else
                ('NOT SUPPORTED' if any(v == 'INADEQUATE' for v in orc.values()) else 'INCONCLUSIVE'))
        if D is None:
            Bc['transmitted_indirect_illumination'] = {'verdict': 'NOT_RUN', 'learned': 'NOT_RUN', 'oracle_level': olab, 'oracle_C1': orc,
                                                       'layout': c1_level(C1, 'receiver')[1]}
        else:
            ok = [t for t, x in D['seeds'].items() if 'criteria' in x and all(x['criteria'][c] for c in ('image_diel', 'field_quality_diel', 'dielectric_signal'))]
            Bc['transmitted_indirect_illumination'] = {'verdict': seeds_label(len(ok), len(D['seeds'])), 'learned_pass_seeds': ok,
                                                       'oracle_level': olab, 'oracle_C1': orc, 'layout': c1_level(C1, 'receiver')[1],
                                                       'rule': 'learned: image_diel, field_quality_diel and dielectric_signal per seed'}
        cv, lay = c1_level(C1, 'floor_caustic')
        Bc['caustic_representation'] = {
            'verdict': label_of(cv), 'HIGH_caustic_oracle_C1': cv, 'layout': lay,
            'direct_caustic_LOW_physical_estimator': smooth_rough_verdict(*[target(A, M, f, {'floor_caustic'}) for f in (smooth, rough)]),
            'learned_floor_caustic_field_error_val': {t: (x.get('val') or {}).get('diel/floor_caustic') for t, x in (D or {}).get('seeds', {}).items()},
            'rule': 'the HIGH caustic representation is the C1 floor_caustic verdict under the selected layout; the direct refractive caustic is '
                    'LOW from the physical estimator (never counted as learned HIGH); learned caustic errors are descriptive'}
    Bc['learned_feasibility'] = V['learned_dielectric_HIGH']
    Bc['dynamic_geometry_reuse'] = V['dynamic_frozen_weight_reuse']
    otgt = target(A, M, lambda k: k in ('O_V0', 'O_moved_V0', 'N_V0'))
    lower = {'estimator': 'NOT SUPPORTED' if (otgt['fail'] or otgt['identity_fail']) else ('INCONCLUSIVE' if otgt['unref'] else 'SUPPORTED'),
             'C1_O_receiver': {lab: C1['fixtures']['O']['rois']['receiver'][lab]['verdict'] for lab in ('coarse', 'spr')} if C1 else 'NOT_RUN',
             'C2_O_full_ok': C2['decisions']['O_full_ok'] if C2 else 'NOT_RUN'}
    if D is None:
        Bc['opaque_fidelity_retention'] = {'verdict': 'NOT_RUN', 'learned': 'NOT_RUN', 'lower_levels': lower}
    elif lower['estimator'] == 'NOT SUPPORTED':
        Bc['opaque_fidelity_retention'] = {'verdict': 'NOT SUPPORTED', 'lower_levels': lower}
    else:
        ok = [t for t, x in D['seeds'].items() if 'criteria' in x and x['criteria']['field_quality_opaque'] and x['criteria']['image_opaque']]
        Bc['opaque_fidelity_retention'] = {'verdict': seeds_label(len(ok), len(D['seeds'])), 'learned_pass_seeds': ok, 'lower_levels': lower,
                                           'rule': 'learned: field_quality_opaque and image_opaque per seed of the shared model'}
    Bc['practical_runtime_viability'] = V['runtime_viability']
    lim['stage_A_unqualified_reference_rois'] = sm['unref'] + rg['unref']
    out = {'amendment1_verdicts': V, 'brief_categories': Bc, 'limitations': lim, 'stops': stops,
           'summary': {'amendment1': {k: v['verdict'] for k, v in V.items()}, 'brief': {k: v['verdict'] for k, v in Bc.items()}}}
    (root / 'verdicts.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out['summary'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
