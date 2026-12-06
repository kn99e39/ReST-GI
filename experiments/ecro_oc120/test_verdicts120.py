"""Unit tests of the WL120 frozen decision rules (verdicts120) on synthetic rows.  python test_verdicts120.py (or pytest)."""
import math
import verdicts120 as V

A, I, P, N = V.ADQ, V.INA, V.PRL, V.NEV
NAN = float('nan')


def r(state, eps=0.03, se=0.005, ssq=0.0, ssq_se=1e-3, er=1.0, er_se=0.002, kind='launch_jackknife'):
    return {'state': state, 'eps': eps, 'se': se, 'signed_sq': ssq, 'signed_sq_se': ssq_se, 'energy_ratio': er, 'energy_se': er_se,
            'se_kind': kind}


def key(share=0.5, ref=True, share1=0.5, ref1=True):
    return {'_class2_share_of_HIGH': share, '_class1_share_of_HIGH': share1, '_ref_ok': ref, '_ref1_ok': ref1}


def gated(arm_states, extra=None):
    """arm_states: {arm: (state RXC, state FC, state CE)} -> rows keyed by the gated (view, ROI)."""
    rows = {k: key() for k in V.GATED}
    for arm, sts in arm_states.items():
        for k, s in zip(V.GATED, sts):
            rows[k][arm] = r(s)
    for k in V.GATED:
        for c in ('ocq_x', 'pt120_vs_pt', 'pt120_vs_cam'):
            rows[k].setdefault(c, r(A))
    rows.update(extra or {})
    return rows


def ci(lo, hi):
    return {'delta': (lo + hi) / 2, 'ci95': [lo, hi]}


def test_z_fw():
    assert abs(V.z_fw(8) - 2.734) < 1e-3
    assert V.z_fw(100) > V.z_fw(8)


def test_contract():
    assert V.contract(r(A), 2.73) is True
    assert V.contract(r(A, ssq=0.01, ssq_se=1e-3), 2.73) is False
    assert V.contract(r(A, er=1.05, er_se=0.002), 2.73) is False
    assert V.contract({}, 2.73) is None
    assert V.contract(r(N, eps=NAN, er=0.0, er_se=0.0), 2.73) is None          # a ROI without signal is not evaluable


def test_b_gate():
    rows = gated({})
    assert V.b_gate(True, rows)['pass']
    assert V.b_gate(False, rows)['cause'] == 'semantics'
    rows2 = gated({}); del rows2[V.GATED[0]]['pt120_vs_cam']
    g = V.b_gate(True, rows2)
    assert not g['pass'] and g['cause'] == 'reference'
    rows3 = gated({}); rows3[V.GATED[1]]['ocq_x'] = r(A, er=0.8, er_se=0.001)
    assert V.b_gate(True, rows3)['cause'] == 'semantics'


def test_optical_ignores_zero_signal_rois():
    rows = gated({})
    rows[('S_VCS', 'object')] = dict(key(share=0.0), ocq_x=r(N, eps=NAN, er=0.0, er_se=0.0))      # no class-2 reads by construction
    rows[('LZ_VTL', 'through_focal')] = dict(key(share=0.002), ocq_x=r(A, er=0.5, er_se=0.001))     # immaterial and failing
    sc = V.o_contract_scan(rows)
    assert sc['ok'] is True and sc['n'] == 3
    assert V.label_optical({'pass': True}, sc, V.SUP, rows) == V.SUP
    assert V.label_optical({'pass': True}, sc, V.CON, rows) == V.CON          # ocq_x ADEQUATE on every gated ROI
    assert V.label_optical({'pass': True}, sc, V.NSUP, rows) == V.CON
    assert V.label_optical({'pass': True}, sc, V.INC, rows) == V.INC          # H_MAP unresolved: not attributed
    assert V.label_optical({'pass': True}, sc, V.CON, {}) == V.INC            # exact traversal not shown adequate
    assert V.label_optical({'pass': False, 'cause': 'semantics'}, sc, V.SUP) == V.NSUP
    assert V.label_optical({'pass': False, 'cause': 'reference'}, sc, V.SUP) == V.NEVL
    rows[('S_V0', 'walls')] = dict(key(ref=False), ocq_x=r(A, er=0.5, er_se=0.001))                 # reference not qualified
    rows[('S_V0', 'object')] = dict(key(), ocq_x=r(A, er=0.5, er_se=0.001, kind='block_bootstrap (fallback)'))  # below jackknife support
    sc1 = V.o_contract_scan(rows)
    assert sc1['ok'] is True and 'S_V0:walls' in sc1['not_scanned'] and 'S_V0:object' in sc1['not_scanned']
    rows[('LZ_V0', 'receiver')] = dict(key(), ocq_x=r(A, er=0.9, er_se=0.001))                     # material failure
    sc2 = V.o_contract_scan(rows)
    assert sc2['failed'] == ['LZ_V0:receiver'] and V.label_optical({'pass': True}, sc2, V.SUP, rows) == V.NSUP
    assert V.label_optical({'pass': True}, V.o_contract_scan({}), V.SUP) == V.NEVL


STOR = {g: 6_291_456 for g in V.G_ARMS}
STOR.update({'SA_coarse_m1': 24_576, 'SA_coarse_m4': 98_304, 'SA_spr_m1': 393_216, 'SA_spr_m4': 1_572_864, 'SA_f8_m1': 1_572_864,
             'SA_coarse_m16': 393_216})
STOR.update({'m1_coarse_m1': 1_146_880, 'm1_coarse_m4': 4_587_520, 'm1_spr_m1': 18_350_080, 'm1_spr_m4': 73_400_320,
             'm1_f8_m4': 293_601_280, 'm0_coarse_m1': 229_376, 'm0_spr_m4': 14_680_064})


def all_g(state):
    return {g: (A, state, A) for g in V.G_ARMS}


def test_h_map_supported():
    rows = gated({**all_g(I), 'm1_coarse_m4': (A, A, A)})
    diffs = {(g, 'm1_coarse_m4'): ci(0.05, 0.2) for g in V.G_ARMS if STOR[g] >= STOR['m1_coarse_m4']}
    lab, why = V.h_map(rows, STOR, diffs)
    assert lab == V.SUP and why['decisive_map'] == 'm1_coarse_m4'


def test_h_map_conditional():
    rows = gated({**all_g(I), 'm1_coarse_m4': (A, I, A)})
    diffs = {(g, 'm1_coarse_m4'): ci(0.01, 0.1) for g in V.G_ARMS if STOR[g] >= STOR['m1_coarse_m4']}
    assert V.h_map(rows, STOR, diffs)[0] == V.CON
    rows2 = gated({**all_g(I), 'm1_f8_m4': (A, A, A)})
    assert V.h_map(rows2, STOR, {})[0] == V.CON          # adequate only above S_G_MAX


def test_h_map_not_supported_needs_a_smaller_or_equal_grid():
    rows = gated({**all_g(I), **{m: (A, I, A) for m in V.MAP_ARMS}})
    dom = {(g, m): ci(-0.2, -0.01) for m in V.MAP_ARMS for g in V.G_ARMS if STOR[g] <= STOR[m]}
    assert V.h_map(rows, STOR, dom)[0] == V.NSUP
    # frontier crossing: each small map beats every smaller grid but a larger grid beats it -> not NOT_SUPPORTED
    cross = {}
    for m in V.MAP_ARMS:
        for g in V.G_ARMS:
            cross[(g, m)] = ci(0.01, 0.2) if STOR[g] <= STOR[m] else ci(-0.2, -0.01)
    assert V.h_map(rows, STOR, cross)[0] == V.INC


def test_h_map_g_adequate_needs_less_storage():
    rows = gated({**{g: (A, A, A) for g in V.G_ARMS}, 'm1_coarse_m4': (A, A, A)})
    assert V.h_map(rows, STOR, {})[0] != V.SUP


def test_h_map_no_rows():
    assert V.h_map(gated({}), STOR, {})[0] == V.NEVL


def test_input_sufficiency():
    assert V.input_sufficiency(gated({'ocq_S1': (A, A, A), 'ocq_S2': (A, A, A), 'ocq_S4': (A, A, A)}))[:2] == (V.SUP, 1)
    assert V.input_sufficiency(gated({'ocq_S1': (A, I, A), 'ocq_S2': (A, I, A), 'ocq_S4': (A, A, A)}))[:2] == (V.CON, 4)
    assert V.input_sufficiency(gated({'ocq_S1': (A, I, A), 'ocq_S2': (A, I, A), 'ocq_S4': (I, A, A), 'ocq_S8': (A, A, I)}))[:2] == (V.NSUP, None)
    assert V.input_sufficiency(gated({'ocq_S1': (A, I, A), 'ocq_S2': (A, I, A), 'ocq_S4': (I, A, A), 'ocq_S8': (A, A, A)}))[:2] == (V.CON, 8)
    assert V.input_sufficiency(gated({'ocq_S1': (A, P, A), 'ocq_S2': (A, I, A), 'ocq_S4': (A, P, A)}))[:2] == (V.INC, None)


def through(s1, s4, s8, ref1=True, share1=0.5):
    out = {}
    for k in V.THROUGH_ROIS:
        out[k] = dict(key(share1=share1, ref1=ref1), c1_S1=r(s1), c1_S4=r(s4), c1_S8=r(s8))
    return out


def test_output_sufficiency():
    assert V.output_sufficiency(V.SUP, through(A, A, A))[0] == V.SUP
    assert V.output_sufficiency(V.CON, through(A, A, A))[0] == V.CON          # input relocated
    assert V.output_sufficiency(V.SUP, through(I, A, A))[0] == V.CON
    assert V.output_sufficiency(V.SUP, through(I, I, I))[0] == V.NSUP
    assert V.output_sufficiency(V.NSUP, through(A, A, A))[0] == V.NSUP
    assert V.output_sufficiency(V.SUP, through(I, P, P))[0] == V.INC
    assert V.output_sufficiency(V.SUP, through(A, A, A, ref1=False))[0] == V.NEVL
    assert V.output_sufficiency(V.SUP, through(A, A, A, share1=0.001))[0] == V.NEVL
    # each refined level INADEQUATE on some through ROI (different ROIs): no refined level is adequate on both -> NOT_SUPPORTED
    t = through(I, P, P)
    t[V.THROUGH_ROIS[0]]['c1_S4'] = r(I); t[V.THROUGH_ROIS[1]]['c1_S8'] = r(I)
    assert V.output_sufficiency(V.SUP, t)[0] == V.NSUP


HSTOR = {'ocq_S1': 0, 'ocq_S2': 1_327_104, 'ocq_S4': 6_635_520, 'ocq_S8': 27_869_184, 'm1_coarse_m1_S1': 1_146_880,
         'SA_coarse_m1': 24_576, 'SA_f8_m4': 6_291_456}


def test_h_eff():
    ok = {'ray_ok': {'exact': True, 'map': True}}
    rows = gated({'ocq_S1': (A, A, A)})
    assert V.h_eff(rows, HSTOR, ok, {})[0] == V.SUP
    assert V.h_eff(rows, HSTOR, {'ray_ok': {'exact': False, 'map': True}}, {})[0] == V.CON
    assert V.h_eff(rows, HSTOR, {'ray_ok': {'exact': None, 'map': None}}, {})[0] == V.NEVL
    assert V.h_eff(rows, HSTOR, {}, {})[0] == V.NEVL                                   # no bench
    rows4 = gated({'ocq_S1': (A, I, A), 'ocq_S4': (A, A, A)})
    assert V.h_eff(rows4, HSTOR, ok, {})[0] == V.CON                                   # 6.6 MB > S_G_MAX (slot form)
    rows_g = gated({'ocq_S2': (A, A, A), 'SA_coarse_m1': (A, A, A)})
    assert V.h_eff(rows_g, HSTOR, ok, {})[0] == V.CON                                  # a 24 KB grid is adequate as well
    rows_m = gated({'ocq_S1': (A, I, A), 'm1_coarse_m1_S1': (A, A, A)})
    assert V.h_eff(rows_m, HSTOR, {'ray_ok': {'exact': False, 'map': True}}, {})[0] == V.SUP
    rows_n = gated({'ocq_S1': (A, I, A)})
    assert V.h_eff(rows_n, HSTOR, ok, {'dominates': True})[0] == V.CON
    lab, why = V.h_eff(rows_n, HSTOR, ok, {'dominates': False})
    assert lab == V.NSUP and why['cause'].startswith('external-field sufficiency')         # the only evaluated arm is INADEQUATE
    rows_p = gated({'ocq_S1': (A, I, A), 'ocq_S2': (A, P, A)})
    assert V.h_eff(rows_p, HSTOR, ok, {})[1]['cause'] == 'unresolved physical evidence (H_EFF)'   # an evaluated arm is unresolved
    rows_i = gated({a: (A, I, A) for a in HSTOR if a.startswith(('ocq_S', 'm1_'))})
    assert V.h_eff(rows_i, HSTOR, ok, {})[1]['cause'] == 'external-field sufficiency (no practical configuration adequate)'
    assert V.h_eff(rows4, HSTOR, ok, {})[1]['cause'] == 'computational cost'
    assert V.h_eff(rows_m, HSTOR, {'ray_ok': {'exact': False, 'map': True}}, {}, maps_stopped=True)[0] == V.NSUP


def reuse_rows(src_state, rig_state, ext_state=A, base=A, lens_share=0.5, l=1):
    rows = {}
    for k in [('S_V0', 'receiver_minus_caustic'), ('S_VCS', 'floor_caustic')]:
        rows[k] = dict(key(), **{a: r(base) for a in (f'ocq_S{l}', 'm1_coarse_m4', 'm1_spr_m4')})
    for li in (128, 129):
        rows[(f'S_V0_l{li}', 'receiver_minus_caustic')] = dict(key(), **{a: r(src_state) for a in (f'ocq_S{l}', 'm1_coarse_m4', 'm1_spr_m4')})
        rows[(f'S_ZC_l{li}', 'floor_caustic')] = dict(key(), **{a: r(src_state) for a in (f'ocq_S{l}', 'm1_coarse_m4', 'm1_spr_m4')})
    rows[('S_moved_V0', 'receiver_minus_caustic')] = dict(key(), **{a: r(rig_state) for a in ('m1_coarse_m4', 'm1_spr_m4')})
    for v in ('LZ_VCL', 'LZ_moved_VCL', 'LZ_rot_VCL'):
        for roi in ('focal', 'annulus'):
            rows[(v, roi)] = dict(key(share=lens_share), **{a: r(base if v == 'LZ_VCL' else rig_state) for a in ('m1_L72_m4', 'm1_L72x4_m4')})
    for v in ('LZ_V0', 'LZ_P_V0'):
        rows[(v, 'receiver')] = dict(key(), **{a: r(base if v == 'LZ_V0' else ext_state) for a in ('m1_L72_m4', 'm1_L72x4_m4', f'ocq_S{l}')})
    return rows


def test_h_reuse():
    ok = {'T7': {'pass': True}, 'T11': {'pass': True}}
    good = {('S_moved_V0', 'receiver', 'm1_coarse_m4'): ci(-0.004, 0.006), ('LZ_moved_VCL', 'focal', 'm1_L72_m4'): ci(-0.002, 0.003)}
    lab, why = V.h_reuse(reuse_rows(A, A), 1, ok, good)
    assert lab == V.SUP
    # label preservation is descriptive: a configuration-dependent adequacy change does not decide H_REUSE
    lab, why = V.h_reuse(reuse_rows(I, I), 1, ok, good)
    assert lab == V.SUP and why['label_preservation_descriptive']['source'][0] == V.NSUP
    bad = {**good, ('S_moved_V0', 'walls', 'm1_spr_m4'): ci(0.02, 0.05)}
    lab, why = V.h_reuse(reuse_rows(A, A), 1, ok, bad)
    assert lab == V.NSUP and why['causes'] == ['optical representation (reuse)']
    assert V.h_reuse(reuse_rows(A, A), 1, {'T7': {'pass': False}, 'T11': {'pass': True}}, good)[0] == V.NSUP
    assert V.h_reuse(reuse_rows(A, A), 1, ok, {})[0] == V.NEVL
    assert V.h_reuse(reuse_rows(A, A), 1, ok, {**good, ('LZ_moved_VCL', 'annulus', 'm1_L72x4_m4'): ci(-0.01, 0.03)})[0] == V.INC
    assert V.h_reuse(reuse_rows(A, A), 1, ok, {('S_moved_V0', 'receiver', 'm1_coarse_m4'): {'error': 'x'}})[0] == V.NEVL
    only_sph = {('S_moved_V0', 'receiver', 'm1_coarse_m4'): ci(-0.004, 0.006)}
    assert V.h_reuse(reuse_rows(A, A), 1, ok, only_sph)[0] == V.NEVL                    # no lens pair: lens reuse not compared


def e1(c_sph, c_lens):
    return {obj: {f'Cpush_D-opq8|room|{lev}': ci(*c) for lev in ('patch', 'bin')} for obj, c in (('sph', c_sph), ('lens', c_lens))}


def test_h_compose():
    assert V.h_compose(V.SUP, e1((-0.3, -0.1), (-0.2, 0.01)))[0] == V.SUP
    assert V.h_compose(V.CON, e1((-0.3, -0.1), (0.05, 0.2)))[0] == V.CON
    assert V.h_compose(V.SUP, e1((-0.3, -0.1), (-0.01, 0.05)))[0] == V.INC
    assert V.h_compose(V.NSUP, e1((-0.3, -0.1), (-0.3, -0.1)))[0] == V.NSUP
    assert V.h_compose(V.SUP, {'sph': e1((-0.3, -0.1), (0, 0))['sph']})[0] == V.NEVL
    assert V.h_compose(V.INC, e1((-0.3, -0.1), (-0.3, -0.1)))[0] == V.INC


LSTOR = {'SA_L72_m1': 221_184, 'SA_L72_m4': 884_736, 'SA_L72x4_m1': 884_736, 'SA_L72x4_m4': 3_538_944, 'm0_L72_m1': 774_144,
         'm1_L72_m1': 3_870_720, 'm1_L72x4_m4': 247_726_080}


def lens_rows(states, share=0.5, ref=True):
    rows = {}
    for k in [('LZ_V0', 'receiver'), ('LZ_VCL', 'focal'), ('LZ_VCL', 'annulus'), ('LZ_VCL', 'floor_near')]:
        rows[k] = dict(key(share=share if k[1] != 'floor_near' else 0.003, ref=ref), ocq_x=r(A), pt120_vs_cam=r(A),
                       **{a: r(s) for a, s in states.items()})
    # a material ROI below the launch-jackknife support (WL119B: LZ_V0 annulus, 0 full blocks): excluded, its arms NOT_EVALUABLE
    rows[('LZ_V0', 'annulus')] = dict(key(ref=None), ocq_x=r(N, kind='block_bootstrap (fallback)'),
                                      pt120_vs_cam=r(N, kind='block_bootstrap (fallback)'), **{a: r(N) for a in states})
    return rows


def test_lens_transfer():
    sc = {'failed': []}
    assert V.lens_transfer(lens_rows({'ocq_S1': A, 'm0_L72_m1': A, 'SA_L72x4_m4': I}), 1, LSTOR, sc)[0] == V.SUP
    lab, why = V.lens_transfer(lens_rows({'ocq_S1': A, 'm1_L72x4_m4': A}), 1, LSTOR, sc)
    assert lab == V.CON and not why['lens_maps_storage_matched_adequate']              # a map above the lens-G storage does not count
    assert V.lens_transfer(lens_rows({'ocq_S1': A, 'm0_L72_m1': A, 'SA_L72x4_m4': A}), 1, LSTOR, sc)[0] == V.CON
    lab, why = V.lens_transfer(lens_rows({'ocq_S1': I}), 1, LSTOR, sc)
    assert lab == V.NSUP and why['cause'] == 'external-field sufficiency (lens)'
    lab, why = V.lens_transfer(lens_rows({'ocq_S1': A}), 1, LSTOR, {'failed': ['LZ_VCL:focal']})
    assert lab == V.NSUP and why['cause'] == 'optical representation (lens)'
    assert V.lens_transfer(lens_rows({'ocq_S1': A}, ref=None), 1, LSTOR, sc)[0] == V.NEVL
    assert V.lens_transfer(lens_rows({'ocq_S1': A}), None, LSTOR, sc)[0] == V.NEVL
    assert ('LZ_VCL', 'floor_near') not in V.lens_rois(lens_rows({}))                  # immaterial ROI
    assert ('LZ_V0', 'annulus') not in V.lens_rois(lens_rows({}))                      # below the jackknife support
    lab, why = V.lens_transfer(lens_rows({'ocq_S1': A, 'm0_L72_m1': A}), 1, LSTOR, sc)
    assert lab == V.SUP and why['excluded_below_jackknife_support'] == ['LZ_V0:annulus']
    lr = lens_rows({'ocq_S1': I}); lr[('LZ_VCL', 'focal')]['_ref_ok'] = None
    assert V.lens_transfer(lr, 1, LSTOR, sc)[0] == V.NSUP                              # a measured failure is not hidden
    assert V.lens_transfer(lens_rows({'ocq_S1': A, 'm0_L72_m1': A}), 1, LSTOR, sc, maps_stopped=True)[0] == V.CON


def test_phase1():
    L = {'optical': V.SUP, 'H_MAP': V.SUP, 'H_MAP_practical': V.SUP, 'input': V.CON, 'output': V.SUP, 'H_EFF': V.SUP, 'H_REUSE': V.SUP,
         'H_COMPOSE': V.SUP, 'lens': V.SUP}
    p = V.phase1(L, {'l_star': 2})
    assert p['demonstrated'] and p['relocations']
    p = V.phase1(dict(L, input=V.NSUP))
    assert not p['demonstrated'] and 'external-field sufficiency' in p['blockers']
    p = V.phase1(dict(L, lens=V.INC))
    assert 'unresolved physical evidence (lens)' in p['blockers']
    p = V.phase1(dict(L, H_EFF=V.CON))
    assert p['blockers'] == ['computational cost']
    p = V.phase1(dict(L, H_COMPOSE=V.CON))
    assert p['blockers'] == ['composition']
    p = V.phase1(dict(L, H_REUSE=V.NSUP), {'H_REUSE_causes': ['external-field sufficiency (source)']})
    assert p['blockers'] == ['external-field sufficiency (source)']
    p = V.phase1(dict(L, lens=V.NSUP), {'lens_cause': 'external-field sufficiency (lens)'})
    assert p['blockers'] == ['external-field sufficiency (lens)']
    p = V.phase1(dict(L, output=V.NRUN, H_EFF=V.NRUN))
    assert not p['demonstrated'] and p['not_run'] == ['output', 'H_EFF'] and not p['blockers']
    assert V.phase1(dict(L, lens=V.CON))['caveats']


def test_h_map_practical():
    st_ = dict(STOR, **{'m1_coarse_m4_S1': 4_587_520, 'm1_coarse_m4_S2': 4_587_520 + 1_327_104, 'm1_coarse_m4_S4': 4_587_520 + 6_635_520})
    rows = gated({'m1_coarse_m4_S1': (A, I, A), 'm1_coarse_m4_S2': (A, A, A), 'm1_coarse_m4_S4': (A, A, A)})
    assert V.h_map_practical(rows, st_, 'm1_coarse_m4')[0] == V.SUP
    rows = gated({'m1_coarse_m4_S1': (A, I, A), 'm1_coarse_m4_S2': (A, I, A), 'm1_coarse_m4_S4': (A, A, A)})
    assert V.h_map_practical(rows, st_, 'm1_coarse_m4')[0] == V.CON                     # adequate only above S_G_MAX
    rows = gated({'m1_coarse_m4_S1': (A, I, A), 'm1_coarse_m4_S2': (I, A, A), 'm1_coarse_m4_S4': (A, A, I)})
    assert V.h_map_practical(rows, st_, 'm1_coarse_m4')[0] == V.NSUP
    assert V.h_map_practical(rows, st_, None)[0] == V.NEVL
    assert V.h_map_practical(gated({}), st_, 'm1_coarse_m4')[0] == V.NEVL
    p = V.phase1({'optical': V.SUP, 'H_MAP': V.SUP, 'H_MAP_practical': V.CON, 'input': V.SUP, 'output': V.SUP, 'H_EFF': V.SUP,
                  'H_REUSE': V.SUP, 'H_COMPOSE': V.SUP, 'lens': V.SUP})
    assert not p['demonstrated'] and p['blockers'] == ['external-field sufficiency (compressed map with a practical field)']


def test_phase1_derived_blockers():
    L = {'optical': V.CON, 'H_MAP': V.NSUP, 'H_MAP_practical': V.NEVL, 'input': V.SUP, 'output': V.SUP, 'H_EFF': V.CON,
         'H_REUSE': V.NRUN, 'H_COMPOSE': V.SUP, 'lens': V.SUP}
    p = V.phase1(L, {'H_EFF_cause': 'computational cost', 'decisive_map': None})
    assert p['blockers'] == ['computational cost', 'optical representation'] and p['not_run'] == ['H_REUSE']
    p = V.phase1(dict(L, optical=V.NEVL, H_MAP=V.SUP, H_MAP_practical=V.SUP, H_EFF=V.SUP, H_REUSE=V.SUP), {'optical_cause': 'reference'})
    assert p['blockers'] == ['unresolved physical evidence (reference not qualified)']
    # STOP_B: every later label NOT_EVALUABLE and no measured cause passed (analyze120 passes H_EFF_cause only without a chain stop)
    stopb = {k: V.NEVL for k in V.REQUIRED}; stopb['optical'] = V.NEVL
    p = V.phase1(stopb, {'H_EFF_cause': None, 'optical_cause': 'reference'})
    assert 'computational cost' not in p['blockers'] and not any(b.startswith('external-field') for b in p['blockers'])
    # a measured O failure is not hidden by a reference-only gate failure
    sc_fail = {'ok': False, 'failed': ['S_V0:walls']}
    assert V.label_optical({'pass': False, 'cause': 'reference'}, sc_fail, V.SUP) == V.NSUP


def test_view_keys_unique():
    import views120 as W
    assert len(set(W.VIEW_KEY.values())) == len(W.VIEW_KEY)
    assert W.view_key('S_ZC_l129') != W.view_key('S_VCS')


def test_combine():
    assert V.combine(V.SUP, V.CON) == V.CON and V.combine(V.CON, V.NSUP) == V.NSUP and V.combine(V.INC, V.NEVL) == V.NEVL


if __name__ == '__main__':
    n = 0
    for nm, fn in sorted(globals().items()):
        if nm.startswith('test_') and callable(fn):
            fn(); n += 1
    print(f'{n} tests passed')
