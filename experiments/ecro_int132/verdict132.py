"""WL132 verdict: V1-V17 (V14a-e) and the central verdict, applied literally from protocol132.json["verdicts"].

Reads only recorded evidence (no rendering, no training, stdlib only):
  Stage B   results/int132/primary/stageB/*, results/int132/regress/*.json (suites run at the frozen head), logs/B_tests132.log
  training  results/int132/primary/train/{probe_gate.json, lr3_<arm>_s<seed>/, d01_<arm>_s<seed>/}
  phase 2   results/int132/primary/eval/{lr3,c4,lr3edit,xri,d01,res}/<module result>.json
  Amend. 3  results/int132/primary/train/d01_*/training.json, lr3_*/training.json (trigger), results/int132/mis_fallback/ (if run)

Each V is {label, clauses, evidence, missing}. A missing input that a rule needs gives NOT_TESTED for that V (missing listed); the
central verdict is then computed from the labels as they stand and marked incomplete. Mapping notes (recorded in the output):
  * V2 "LR3 sidecar group z SD in [0.9, 1.1] (sidecar_ztest)": no module emits a key of that name. The literal mapping used is the
    per-patch (group) z SD of the sidecar vs the independent native field_components reference
    (lr3_132 selftest D_pointwise.sidecar_vs_independent_field_components.patch_z_sd); the identical-estimator null control
    (null_native2spp_vs_independent_field_components.patch_z_sd) and the sidecar-vs-null KS test are reported, not gated.
  * V1 B6 = regress suite wl126d_stageD_all (WL126D Stage D, all views); B7 = tests128, tests130, opaque130, tests130a;
    B3 = every regress suite run at the frozen head (declared inherited failures test117_lr3 T3 / T8 are inside the suite verdicts).
  * Where a rule names no label for an observed outcome (V3 probe passed but no seed completed; V4 core clause failed; V10 other
    than a D2P double count; V11 frames incomplete), the label is INCONCLUSIVE with a note; no NOT_SUPPORTED is inferred.
  * V1 CONDITIONALLY needs a stated non-code reason or a documented intended correction; this script cannot establish either, so a
    failed parity gives NOT_SUPPORTED and a suite that did not produce a verdict is listed under needs_statement.

  python verdict132.py [--root results/int132] [--out results/int132/primary/verdict132.json]
  python verdict132.py --selftest
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FROZEN_HEAD = '67bc609e'
S, C, N, I, T = 'SUPPORTED', 'CONDITIONALLY_SUPPORTED', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_TESTED'
LR3_SEEDS = (13201, 13202)
D01_SEEDS = (13211, 13212)
STEPS = 24000


def jload(p):
    p = Path(p)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def log_json(p):
    p = Path(p)
    if not p.exists():
        return None
    t = p.read_text(encoding='utf-8', errors='replace')
    i = t.find('{')
    try:
        return json.loads(t[i:]) if i >= 0 else None
    except Exception:
        j = t.rfind('\n{')
        return json.loads(t[j + 1:]) if j >= 0 else None


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def V(label, clauses=None, evidence=None, missing=None, note=None):
    r = {'label': label, 'clauses': clauses or {}, 'evidence': evidence or {}, 'missing': sorted(set(missing or []))}
    if note:
        r['note'] = note
    return r


def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# ------------------------------------------------------------------------------------------------------------------ inputs
class Inputs:
    def __init__(self, root):
        self.root = Path(root)
        P = self.P = self.root / 'primary'
        self.B = P / 'stageB'
        self.files = {}
        self.regress = {}
        for f in sorted((self.root / 'regress').glob('*.json')):
            d = jload(f)
            if isinstance(d, dict) and 'suite' in d and str(d.get('head', '')).startswith(FROZEN_HEAD):
                self.regress[d['suite']] = d
                self.files[f'regress/{f.name}'] = sha(f)
        self.tests132 = log_json(P / 'logs' / 'B_tests132.log')
        self.steps = self._steps_tsv(P / 'steps.tsv')
        names = {'b4': 'b4/b4_result.json', 'groupAB': 'xri_groupAB/groupAB_result.json',
                 'lr3_st': 'lr3_132_selftest_abs.json', 'd01_st': 'd01_132_selftest.json', 'opt_st': 'optical_132_selftest.json',
                 'xri_st': 'xri_132_selftest.json', 'edit_st': 'lr3_edit132_selftest.json'}
        self.sb = {k: self._load(self.B / v) for k, v in names.items()}
        T_ = P / 'train'
        self.probe = self._load(T_ / 'probe_gate.json')
        self.train = {}
        for arm in ('h2', 'scalar'):
            for s in LR3_SEEDS:
                self.train[f'lr3_{arm}_s{s}'] = self._run(T_ / f'lr3_{arm}_s{s}')
            for s in D01_SEEDS:
                self.train[f'd01_{arm}_s{s}'] = self._run(T_ / f'd01_{arm}_s{s}')
        E = P / 'eval'
        ev = {'lr3': 'lr3/lr3_result.json', 'c4': 'c4/c4_dense132_result.json', 'lr3edit': 'lr3edit/lr3edit_result.json',
              'xri': 'xri/xri_result.json', 'd01': 'd01/d01_result.json', 'res': 'res/res_result.json'}
        self.ev = {k: self._load(E / v) for k, v in ev.items()}
        self.mis = self._load(self.root / 'mis_fallback' / 'mis_result.json')

    def _load(self, p):
        d = jload(p)
        if d is not None:
            self.files[str(Path(p).relative_to(self.root))] = sha(p)
        return d

    @staticmethod
    def _steps_tsv(p):
        rows = {}
        if Path(p).exists():
            for ln in Path(p).read_text(encoding='utf-8').splitlines()[1:]:
                f = ln.split('\t')
                if len(f) >= 2:
                    rows.setdefault(f[0], []).append(f[1])
        return rows

    def _run(self, d):
        d = Path(d)
        r = {'dir': str(d), 'exists': d.exists(), 'training': self._load(d / 'training.json') if d.exists() else None, 'phi': {}}
        sj = d / 'steps.jsonl'
        if sj.exists():
            want = {1, 3000, 12000, STEPS}
            with open(sj, encoding='utf-8') as f:
                for ln in f:
                    try:
                        row = json.loads(ln)
                    except Exception:
                        continue
                    if row.get('step') in want:
                        r['phi'][row['step']] = get(row, 'gmod', 'head_phi')
        return r


# ------------------------------------------------------------------------------------------------------------------ rules
def v1(X):
    miss, ev = [], {}
    st = X.sb['lr3_st']
    if st is None:
        b1 = None; miss.append('stageB/lr3_132_selftest_abs.json')
    else:
        F = st.get('F_native_parity', {})
        b1 = bool(get(F, 'table', 'pass_brief') and get(F, 'frame_640x360_spp1', 'pass_frames_1e-7')
                  and get(F, 'frame_640x360_spp4', 'pass_frames_1e-7'))
        ev['B1'] = {'table_rel_l1': get(F, 'table', 'int_vs_native_rel_l1'), 'pass_brief': get(F, 'table', 'pass_brief'),
                    'frames_spp1': get(F, 'frame_640x360_spp1', 'pass_frames_1e-7'),
                    'frames_spp4': get(F, 'frame_640x360_spp4', 'pass_frames_1e-7')}
    reg = {k: {'verdict': d.get('verdict'), 'returncode': d.get('returncode'), 'killed': d.get('killed'),
               'historical_failures': get(d, 'detail', 'historical_failures'), 'n_checks': get(d, 'detail', 'n_checks'),
               'n_pass_now': get(d, 'detail', 'n_pass_now'), 'regressed_n': len(get(d, 'detail', 'regressed') or [])}
           for k, d in X.regress.items()}
    ev['regress_suites_at_frozen_head'] = reg
    if not reg:
        miss.append('results/int132/regress/*.json at the frozen head')
    b3 = bool(reg) and all(v['verdict'] == 'PASS' for v in reg.values())
    b6s = reg.get('wl126d_stageD_all')
    b6 = None if b6s is None else b6s['verdict'] == 'PASS'
    if b6s is None:
        miss.append('regress wl126d_stageD_all')
    b7n = ('tests128', 'tests130', 'opaque130', 'tests130a')
    b7 = all(reg.get(k, {}).get('verdict') == 'PASS' for k in b7n) if all(k in reg for k in b7n) else None
    if b7 is None:
        miss.append('regress B7 suites')
    b4 = get(X.sb['b4'], 'pass')
    b5 = get(X.sb['groupAB'], 'pass_primary_RAW_U_G_T')
    for k, v in (('B4', b4), ('B5', b5)):
        if v is None:
            miss.append(f'stageB {k}')
    cl = {'B1': b1, 'B3': b3, 'B4': b4, 'B5': b5, 'B6': b6, 'B7': b7}
    not_run = [k for k, v in reg.items() if v['verdict'] not in ('PASS', 'REGRESSION')]
    failed = [k for k, v in cl.items() if v is False]
    if any(v is None for v in cl.values()):
        lab = T
    elif not failed:
        lab = S
    else:
        lab = N
    return V(lab, cl, ev, miss, note={'failed_checks': failed, 'regress_failed': [k for k, v in reg.items() if v['verdict'] != 'PASS'],
                                      'needs_statement_non_code_reason': not_run,
                                      'rule_application': 'a failed parity gives NOT_SUPPORTED unless it is a documented intended '
                                                          'correction or a suite that could not run for a stated non-code reason; '
                                                          'none is documented for the failed checks'})


def v2(X):
    miss, ev, cl = [], {}, {}
    t = X.tests132
    cl['tests132_all_pass'] = None if t is None else bool(t.get('all_pass'))
    if t is None:
        miss.append('logs/B_tests132.log')
    else:
        ev['tests132'] = {k: t.get(k) for k in ('T6_deposit_identity_max_err', 'T7_full_rectangle_exact_vs_analytic_max_abs',
                                                'T7_subrectangle_exact_vs_analytic_max_abs')}
        cl['exact_masses_vs_analytic_le_1e-12'] = max(t.get('T7_full_rectangle_exact_vs_analytic_max_abs', 1),
                                                      t.get('T7_subrectangle_exact_vs_analytic_max_abs', 1)) <= 1e-12
    st = X.sb['lr3_st']
    if st is None:
        miss.append('stageB/lr3_132_selftest_abs.json')
        cl['sigma_identity_LR3_le_1e-6'] = None; cl['sidecar_group_z_sd_in_0p9_1p1'] = None
    else:
        sl = get(st, 'C_source', 'scene_light', 'sigma_identity_rel_l1')
        ev['sigma_identity_LR3_rel_l1'] = sl
        cl['sigma_identity_LR3_le_1e-6'] = sl is not None and sl <= 1e-6
        dp = st.get('D_pointwise', {})
        z = get(dp, 'sidecar_vs_independent_field_components', 'patch_z_sd')
        ev['sidecar_group_z'] = {'mapped_key': 'D_pointwise.sidecar_vs_independent_field_components.patch_z_sd', 'value': z,
                                 'null_control_patch_z_sd': get(dp, 'null_native2spp_vs_independent_field_components', 'patch_z_sd'),
                                 'slot_z_sd': get(dp, 'sidecar_vs_independent_field_components', 'z_sd'),
                                 'sidecar_vs_null_ks': dp.get('sidecar_vs_null_z_ks')}
        cl['sidecar_group_z_sd_in_0p9_1p1'] = z is not None and 0.9 <= z <= 1.1
    d = X.sb['d01_st']
    if d is None:
        miss.append('stageB/d01_132_selftest.json'); cl['sigma_identity_D01_le_1e-6'] = None
    else:
        vals = [get(d, 'source', k, 'identity_sum_m_sigma_vs_s_rel_max') for k in ('sigma_info_sphere', 'sigma_info_slab')]
        ev['sigma_identity_D01_rel_max'] = vals
        cl['sigma_identity_D01_le_1e-6'] = all(v is not None and v <= 1e-6 for v in vals)
    o = X.sb['opt_st']
    if o is None:
        miss.append('stageB/optical_132_selftest.json'); cl['deposit_flux_closure_le_1e-6'] = None
    else:
        dc = get(o, 'deposition_closure') or {}
        vals = [v.get('max_deposit_vs_hit_rel') for v in dc.values() if isinstance(v, dict) and 'max_deposit_vs_hit_rel' in v]
        t6 = (t or {}).get('T6_deposit_identity_max_err')
        ev['deposit_closure'] = {'optical_max_deposit_vs_hit_rel': vals, 'tests132_T6_deposit_identity_max_err': t6}
        cl['deposit_flux_closure_le_1e-6'] = bool(vals) and max(vals) <= 1e-6 and (t6 is None or t6 <= 1e-6)
    res, dd = X.ev['res'], X.ev['d01']
    if res is None:
        miss.append('eval/res'); cl['iface_LR3_frames'] = None
    else:
        lr3 = {a: get(res, 'parts', a, 'checks', f'{a}_iface_frame_check', 'pass') for a in ('c2', 'c3')}
        ev['iface_LR3'] = lr3
        cl['iface_LR3_frames'] = all(v is True for v in lr3.values())
    if dd is None:
        miss.append('eval/d01'); cl['iface_D01_frames'] = None
    else:
        arms = {f'{c}.{a}': get(v, 'frame_checks', 'iface_ok_all') for c, cv in get(dd, 'stageD', 'configs', default={}).items()
                for a, v in cv.get('arms', {}).items()}
        ev['iface_D01'] = arms
        cl['iface_D01_frames'] = bool(arms) and all(v is True for v in arms.values())
    if any(v is False for v in cl.values()):
        lab = N
    elif any(v is None for v in cl.values()):
        lab = T
    else:
        lab = S
    return V(lab, cl, ev, miss)


def v3(X):
    miss, ev = [], {}
    pg = X.probe
    if pg is None:
        return V(T, {}, {}, ['train/probe_gate.json'])
    dec = pg.get('decision')
    ev['probe'] = {'decision': dec, 'clauses': pg.get('clauses')}
    if dec != 'PROCEED':
        return V(N, {'probe_qualifies': False}, ev)
    per = {}
    for s in LR3_SEEDS:
        r = X.train[f'lr3_h2_s{s}']
        tr = r['training'] or {}
        phi = {k: r['phi'].get(k) for k in (1, 12000, STEPS)}
        per[s] = {'status': tr.get('status'), 'last_step': tr.get('last_step'),
                  'completed': tr.get('status') == 'completed' and tr.get('last_step') == STEPS,
                  'phi_grad': phi, 'phi_nonzero_1_12000_24000': all(v is not None and v > 0 for v in phi.values()),
                  'nonfinite_stop': str(tr.get('status', '')).startswith('STOP_NONFINITE')}
        per[s]['ok'] = per[s]['completed'] and per[s]['phi_nonzero_1_12000_24000'] and not per[s]['nonfinite_stop']
        if r['training'] is None:
            miss.append(f'train/lr3_h2_s{s}/training.json')
    ev['C3'] = per
    n = sum(per[s]['ok'] for s in LR3_SEEDS)
    lab = S if n == 2 else C if n == 1 else (T if miss else I)
    return V(lab, {'probe_qualifies': True, 'seeds_ok': n}, ev, miss,
             note=None if n else 'probe qualified but no C3 seed completed: the rule defines no label for this case (INCONCLUSIVE)')


def v4(X, v1r):
    lr, c4 = X.ev['lr3'], X.ev['c4']
    miss = []
    b6 = v1r['clauses'].get('B6')
    b1 = v1r['clauses'].get('B1')
    frac = None
    if lr is None:
        miss.append('eval/lr3')
    else:
        frac = all(get(lr, 'V_inputs', 'V4', 'per_seed', f's{s}', 'fraction_gt_0p5') is True for s in LR3_SEEDS)
    c4m = None if c4 is None else bool(get(c4, 'verdict_inputs', 'V4_C4_measured'))
    if c4 is None:
        miss.append('eval/c4')
    cl = {'B6': b6, 'C2_eq_C1_B1': b1, 'nonbroadcast_sender_frac_gt_0p5': frac, 'C4_measured': c4m}
    core = [b6, b1, frac]
    if any(v is False for v in core):
        lab = I
    elif any(v is None for v in core):
        lab = T
    else:
        lab = S if c4m else C
    return V(lab, cl, {'V4_inputs': get(lr, 'V_inputs', 'V4'), 'c4': get(c4, 'verdict_inputs')}, miss,
             note='the rule names SUPPORTED / CONDITIONALLY only; a failed core clause has no label in the rule (INCONCLUSIVE)')


def v5(X):
    lr = X.ev['lr3']
    if lr is None:
        return V(T, missing=['eval/lr3'])
    v = get(lr, 'V_inputs', 'V5')
    med = {s: get(v, f's{s}', 'median') for s in LR3_SEEDS}
    deg = {s: get(v, f's{s}', 'degenerate') for s in LR3_SEEDS}
    ve = get(v, 'VE_ci_lower_gt_0') or {}
    nondeg = all(m is not None and m > 1e-3 for m in med.values())
    degen = any(m is not None and m <= 1e-6 for m in med.values())
    ve_any = any(ve.get(f's{s}') is True for s in LR3_SEEDS)
    lab = N if degen else (S if nondeg and ve_any else C if nondeg else I)
    return V(lab, {'median_spread_gt_1e-3_all_seeds': nondeg, 'VE_lower_gt_0_any_seed': ve_any, 'degenerate_any': degen},
             {'median': med, 'degenerate_flag': deg, 'VE_ci_lower_gt_0': ve})


def v12(X):
    lr = X.ev['lr3']
    if lr is None:
        return V(T, missing=['eval/lr3'])
    v = get(lr, 'V_inputs', 'V12') or {}
    keys = ('i_not_collapsed', 'ii_Mbin_le_1p10_C3s', 'iii_GI_ldr_le_1p10_C3s', 'iv_VE_lower_gt_0', 'v_Mbin_and_GI_le_1p25_C1')
    per = {s: {k: get(v, f's{s}', k) for k in keys} for s in LR3_SEEDS}
    miss = [f'V12 s{s}' for s in LR3_SEEDS if any(x is None for x in per[s].values())]
    if miss:
        return V(T, per, v, miss)
    return V(v12_label(per), per, v)


def v12_label(per):
    a = [all(p.values()) for p in per.values()]
    b = [p['i_not_collapsed'] and p['ii_Mbin_le_1p10_C3s'] and p['iii_GI_ldr_le_1p10_C3s'] for p in per.values()]
    if all(a):
        return S
    if all(b) or (any(a) and all(b)):
        return C
    if all(not p['i_not_collapsed'] for p in per.values()) or all(not p['ii_Mbin_le_1p10_C3s'] for p in per.values()):
        return N
    return I


def d01_rule(X, key):
    d = X.ev['d01']
    if d is None:
        return V(T, missing=['eval/d01'])
    r = get(d, 'rule_inputs', key)
    if r is None:
        return V(T, missing=[f'd01 rule_inputs.{key}'])
    return V(r.get('derived_label_D01'), {'primary': r.get('primary'), 'replicate_reported': r.get('replicate_reported')}, r,
             note='label = the module derivation of the frozen rule (eval132_d01 label_witness / combine_witness over SPH and RSPH)')


def v10(X, v1r):
    d, lr = X.ev['d01'], X.ev['lr3']
    miss = []
    if d is None:
        miss.append('eval/d01')
    if lr is None:
        miss.append('eval/lr3')
    if miss:
        return V(T, missing=miss)
    D = get(d, 'rule_inputs', 'V10_D01') or {}
    L = get(lr, 'V_inputs', 'V10_LR3') or {}
    d2p = bool(D.get('double_count_in_D2P'))
    cl = {'no_double_count_D2P_and_D3': D.get('no_double_count_D2P_and_D3'), 'omissions_measured': D.get('omissions_measured'),
          'LR3_closure_and_HIGH_eq_single_plus_tail': bool(L) and all(v.get('pass') for v in L.values()),
          'native_tail_parity_B1': v1r['clauses'].get('B1'), 'double_count_in_D2P': d2p}
    if d2p:
        lab = N
    elif all(cl[k] is True for k in ('no_double_count_D2P_and_D3', 'omissions_measured', 'LR3_closure_and_HIGH_eq_single_plus_tail',
                                      'native_tail_parity_B1')):
        lab = S
    else:
        lab = I
    return V(lab, cl, {'D01': D, 'LR3': L}, note='the rule defines SUPPORTED and NOT_SUPPORTED (D2P double count) only; other '
                                               'failures are labelled INCONCLUSIVE')


def v11(X):
    d, lr = X.ev['d01'], X.ev['lr3']
    miss = [m for m, x in (('eval/d01', d), ('eval/lr3', lr)) if x is None]
    if miss:
        return V(T, missing=miss)
    L = get(lr, 'V_inputs', 'V11_LR3') or {}
    D = get(d, 'rule_inputs', 'V11_D01') or {}
    lr3_arms = {k: v for k, v in L.items() if k not in ('Z', 'C1')}
    lr3_ok = bool(lr3_arms) and all(v.get('pass') and v.get('complete_EMIT_LOW_HIGH') for v in lr3_arms.values())
    frames = lr3_ok and bool(D.get('complete_raw_frames_all'))
    closure = bool(D.get('xri_closure_all_le_1e-6')) and all((v.get('frame_xri_closure_rel_l1_max') or 1) <= 1e-6
                                                             for v in lr3_arms.values())
    bound = bool(D.get('D2P_bound_all'))
    cl = {'complete_raw_frames_LR3': lr3_ok, 'complete_raw_frames_D01': D.get('complete_raw_frames_all'),
          'frame_xri_closure_le_1e-6': closure, 'D2P_bound': bound}
    if frames and closure and bound:
        lab = S
    elif frames and closure:
        lab = C
    else:
        lab = I
    return V(lab, cl, {'LR3': L, 'D01': D}, note='frames incomplete or closure failing has no label in the rule (it names only '
                                                 'SUPPORTED / CONDITIONALLY): INCONCLUSIVE; D01 note: ' + str(D.get('note')))


def v13(X):
    le, d = X.ev['lr3edit'], X.ev['d01']
    miss = [m for m, x in (('eval/lr3edit', le), ('eval/d01', d)) if x is None]
    if miss:
        return V(T, missing=miss)
    E = {'E_LR3_geo': get(le, 'V13_inputs', 'E_LR3_geo'), 'E_LR3_light': get(le, 'V13_inputs', 'E_LR3_light'),
         'E_D01_geo': get(d, 'rule_inputs', 'V13_D01', 'E_D01_geo'), 'E_D01_rgb': get(d, 'rule_inputs', 'V13_D01', 'E_D01_rgb')}
    if any(v is None for v in E.values()):
        return V(T, missing=[k for k, v in E.items() if v is None])
    pid = all(v.get('parameter_identity') for v in E.values())
    npass = sum(bool(v.get('pass')) for v in E.values())
    lab = N if (not pid or npass <= 2) else S if npass == 4 else C
    return V(lab, {'parameter_identity_all': pid, 'edits_pass': npass}, E,
             note='selective update NOT MEASURED (no backend has one); lr3edit valid_for_verdict=%s' % get(le, 'V13_inputs', 'valid_for_verdict'))


def v14a(X):
    g = X.sb['groupAB']
    if g is None:
        return V(T, missing=['stageB/xri_groupAB'])
    return V(S if g.get('pass_primary_RAW_U_G_T') else N, {'B5_RAW_U_G_T_bitwise': g.get('pass_primary_RAW_U_G_T')},
             {k: g.get(k) for k in g if k.startswith('pass')})


def v14_xri(X, key):
    x = X.ev['xri']
    if x is None:
        return V(T, missing=['eval/xri'])
    b = x.get(key)
    if b is None:
        return V(T, missing=[f'xri.{key}'])
    if key == 'V14b':
        q = b.get('qualification_i_pass') and b.get('qualification_ii_pass') and b.get('UGT_execute_pass')
        return V(S if q else N, {k: b.get(k) for k in ('qualification_i_pass', 'qualification_ii_pass', 'UGT_execute_pass')}, b)
    if key == 'V14c':
        lab = C if b.get('run') and b.get('executed_lr3_checkpoints') else T
        return V(lab, {'run': b.get('run')}, b, note='diagnostic only; at most CONDITIONALLY')
    pm = b.get('per_mode') or {}
    n = sum(bool(get(pm, m, 'all_seeds')) for m in ('U0', 'G0', 'T0'))
    lab = S if n == 3 else C if n >= 1 else N
    return V(lab, {'modes_pass_all_seeds': n}, {'per_mode': pm, 'comparison': b.get('comparison'),
                                                'module_label': b.get('label_literal_rule_all_seeds')})


def v14e(X):
    xs, res = X.sb['xri_st'], X.ev['res']
    miss = []
    if xs is None:
        miss.append('stageB/xri_132_selftest.json')
    if res is None:
        miss.append('eval/res')
    if miss:
        return V(T, missing=miss)
    L = {k: v for k, v in (xs.get('checks') or {}).items() if k.startswith('L_')}
    life = bool(L) and all(v is True for v in L.values())
    o = res.get('v14e_overhead') or {}
    valid = bool(o.get('overhead_measurement_valid'))
    inside = bool(o.get('overhead_clause_pass'))
    lab = N if not life else (S if valid and inside else C)
    return V(lab, {'lifecycle_tests_pass': life, 'overhead_valid': valid, 'overhead_ci_in_0p95_1p05': inside},
             {'lifecycle_checks': L, 'overhead': o})


def v15(X):
    return V(T, note='Stage F gate: opens only if V12 qualifies and a BMW27 amendment is frozen; no such amendment exists')


def v16(X):
    c4, lr, d = X.ev['c4'], X.ev['lr3'], X.ev['d01']
    miss = [m for m, x in (('eval/c4', c4), ('eval/lr3', lr), ('eval/d01', d)) if x is None]
    if miss:
        return V(T, missing=miss)
    vi = c4.get('verdict_inputs') or {}
    dense = bool(vi.get('V16_dense_diagnostic_runs')) and bool(vi.get('dense_relation_valid'))
    lr3_ok = bool(get(lr, 'checks', 'protocol_sha_matches_sources132', default=True)) and lr.get('all_checks_pass') is True
    d01_ok = d.get('all_internal_pass') is True
    sel = 'NOT MEASURED' not in str(vi.get('selective_update', 'NOT MEASURED'))
    if not (lr3_ok and d01_ok):
        lab = N
    elif dense and sel:
        lab = S
    elif dense:
        lab = C
    else:
        lab = I
    return V(lab, {'LR3_backend_consumed_parity': lr3_ok, 'D01_backend_consumed': d01_ok, 'dense_diagnostic_runs': dense,
                   'selective_update_measured': sel}, {'c4': vi})


def v17(X):
    res = X.ev['res']
    if res is None:
        return V(T, missing=['eval/res'])
    v = res.get('v17') or {}
    full = bool(v.get('all_components_measured')) and bool(get(res, 'itemisation', 'all_components_measured_or_structurally_na'))
    le = bool(v.get('ratio_le_1p25'))
    valid = bool(v.get('exclusive_gpu_valid'))
    lab = (S if le else C) if (full and valid) else T
    return V(lab, {'all_measured': full, 'ratio_le_1p25': le, 'exclusive_gpu_valid': valid},
             {'ratio_C2_over_C1': v.get('ratio_C2_over_C1'), 'ratio_C3_over_C1_reported': v.get('ratio_C3_over_C1_reported')})


def central(L):
    sup = {S}
    sc = {S, C}
    if any(L[k] == N for k in ('V1', 'V2', 'V3', 'V10')) or L['V12'] == N or L['V7'] == N or L['V8'] == N:
        return N
    if (all(L[k] == S for k in ('V1', 'V2', 'V3', 'V10', 'V11', 'V12', 'V7', 'V8', 'V9')) and L['V13'] in sc and L['V16'] in sc):
        return S
    if (all(L[k] in sup for k in ('V1', 'V2', 'V3', 'V10')) and all(L[k] in sc for k in ('V11', 'V12', 'V7', 'V8', 'V9', 'V13'))
            and L['V16'] != N):
        return C
    return I


def amendment3(X):
    """Trigger check only (protocol/amendment3_132.json); the fallback results come from mis_d01_132.py if it ran."""
    st = {k: (r['training'] or {}).get('status') for k, r in X.train.items()}
    d01_dead = sorted(k for k, s in st.items() if k.startswith('d01_') and s == 'STOP_DEAD_1000')
    lr3_dead = sorted(k for k, s in st.items() if k.startswith('lr3_') and s == 'STOP_DEAD_1000')
    missing = sorted(k for k, s in st.items() if s is None)
    if d01_dead:
        label = X.mis.get('outcome_label') if X.mis else 'TRIGGERED_PENDING'
    elif lr3_dead:
        label = 'MIS_FALLBACK_INELIGIBLE'
    elif missing:
        label = 'PENDING (training records missing)'
    else:
        label = 'NOT_TRIGGERED'
    return {'label': label, 'statuses': st, 'eligible_dead_stops': d01_dead, 'ineligible_dead_stops_LR3': lr3_dead,
            'missing_training_records': missing, 'mis_result': X.mis,
            'rule': 'trigger = an eligible arm (D01, opaque-only) ends STOP_DEAD_1000; LR3 (point lights) is ineligible'}


def decide(X):
    out = {}
    out['V1'] = v1(X)
    out['V2'] = v2(X)
    out['V3'] = v3(X)
    out['V4'] = v4(X, out['V1'])
    out['V5'] = v5(X)
    out['V6'] = d01_rule(X, 'V6')
    out['V7'] = d01_rule(X, 'V7')
    out['V8'] = d01_rule(X, 'V8')
    out['V9'] = d01_rule(X, 'V9')
    out['V10'] = v10(X, out['V1'])
    out['V11'] = v11(X)
    out['V12'] = v12(X)
    out['V13'] = v13(X)
    out['V14a'] = v14a(X)
    out['V14b'] = v14_xri(X, 'V14b')
    out['V14c'] = v14_xri(X, 'V14c')
    out['V14d'] = v14_xri(X, 'V14d')
    out['V14e'] = v14e(X)
    out['V15'] = v15(X)
    out['V16'] = v16(X)
    out['V17'] = v17(X)
    L = {k: v['label'] for k, v in out.items()}
    incomplete = sorted(k for k, v in out.items() if v['missing'])
    return out, L, central(L), incomplete


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(REPO / 'results' / 'int132'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    root = Path(a.root).resolve()
    X = Inputs(root)
    out, L, cen, inc = decide(X)
    proto = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'protocol132.json'
    res = {'module': 'verdict132', 'protocol': 'int132_v1', 'protocol_sha256': sha(proto),
           'rules': json.loads(proto.read_text(encoding='utf-8'))['verdicts'], 'labels': L, 'central': cen,
           'central_complete': not inc, 'incomplete_verdicts': inc, 'verdicts': out, 'amendment3': amendment3(X),
           'separate_not_in_central': ['V14a', 'V14b', 'V14c', 'V14d', 'V14e', 'V15', 'V17'],
           'stageB_steps_rc': X.steps, 'input_sha256': X.files, 'script_sha256': sha(__file__)}
    outp = Path(a.out) if a.out else root / 'primary' / 'verdict132.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str), encoding='utf-8', newline='\n')
    print(json.dumps({'labels': L, 'central': cen, 'incomplete': inc, 'amendment3': res['amendment3']['label'], 'out': str(outp)},
                     indent=1))
    return 0


def selftest():
    ok = True

    def chk(name, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(('PASS ' if good else 'FAIL ') + name, got, '' if good else f'(want {want})')

    t = {'i_not_collapsed': True, 'ii_Mbin_le_1p10_C3s': True, 'iii_GI_ldr_le_1p10_C3s': True, 'iv_VE_lower_gt_0': True,
         'v_Mbin_and_GI_le_1p25_C1': True}
    f = lambda **k: {**t, **k}  # noqa: E731
    chk('V12 all', v12_label({1: t, 2: t}), S)
    chk('V12 iv fails one', v12_label({1: f(iv_VE_lower_gt_0=False), 2: t}), C)
    chk('V12 iv fails both', v12_label({1: f(iv_VE_lower_gt_0=False), 2: f(iv_VE_lower_gt_0=False)}), C)
    chk('V12 i fails both', v12_label({1: f(i_not_collapsed=False), 2: f(i_not_collapsed=False)}), N)
    chk('V12 ii fails both', v12_label({1: f(ii_Mbin_le_1p10_C3s=False), 2: f(ii_Mbin_le_1p10_C3s=False)}), N)
    chk('V12 i fails one, other full', v12_label({1: f(i_not_collapsed=False), 2: t}), I)
    chk('V12 iii fails one + iv other', v12_label({1: f(iii_GI_ldr_le_1p10_C3s=False), 2: f(iv_VE_lower_gt_0=False)}), I)
    base = {k: S for k in ('V1', 'V2', 'V3', 'V10', 'V11', 'V12', 'V7', 'V8', 'V9', 'V13', 'V16')}
    chk('central all S', central(base), S)
    chk('central V13 C', central({**base, 'V13': C}), S)
    chk('central V12 C', central({**base, 'V12': C}), C)
    chk('central V1 N', central({**base, 'V1': N}), N)
    chk('central V2 N', central({**base, 'V2': N}), N)
    chk('central V8 N', central({**base, 'V8': N}), N)
    chk('central V9 N', central({**base, 'V9': N}), I)
    chk('central V1 C', central({**base, 'V1': C}), I)
    chk('central V16 N', central({**base, 'V16': N}), I)
    chk('central V7 I', central({**base, 'V7': I}), I)
    # end-to-end on the recorded Stage B evidence (training / phase-2 inputs absent -> NOT_TESTED where needed)
    X = Inputs(REPO / 'results' / 'int132')
    out, L, cen, inc = decide(X)
    print('E2E labels', L, 'central', cen, 'incomplete', inc)
    chk('E2E V14a from groupAB', L['V14a'], S)
    chk('E2E V15', L['V15'], T)
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
