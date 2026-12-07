"""WL120 (OCQ v1) frozen decision rules (pure functions; unit-tested in test_verdicts120.py).

Inputs come from analyze120: rows[(view, ROI)] = {arm: row, '_class2_share_of_HIGH': s, '_class1_share_of_HIGH': s1, '_px': n,
'_ref': reference-contract statistics}; an arm row has eps, se, state (ADEQUATE / INADEQUATE / PRECISION_LIMITED / NOT_EVALUABLE: the
WL119B Stage D three-state rule at tol 0.05, SE <= 0.015 for ADEQUATE, support gate D1; a non-finite eps is NOT_EVALUABLE) and the
contract statistics (signed_sq, signed_sq_se, energy_ratio, energy_se).  Paired differences {delta, ci95} (metric_diff on the same
camera launches), storage bytes, costs and the Stage B / E1 results complete the inputs.

Arm names: 'ocq_x' (O: exact correspondence, exact external), 'ocq_S<l>' (C at the external room level l: 1 = 25 cm = the ECRO layout,
2 = 12.5 cm, 4 = 6.25 cm, 8 = 3.125 cm), 'ocq_Sd<l>' / 'ocq_Sdd<l>' (diagnostics), 'm1_<lay>' / 'm0_<lay>' (compressed maps, exact
external), '<map>_S<l>' (map x external level), 'SA_<lay>' (G), 'pt120' (reference), 'c1_*' (class-1 diagnostic).

Materiality (WL119B CLASS2_SHARE_MIN): a (view, ROI) enters a class-2 decision only if its class-2 share of the camera's R1 HIGH is
>= 0.01 (class-1 decisions: class-1 share >= 0.01).  Familywise contract tests use a Bonferroni z over every test of the family
(z_fw(n) = Phi^-1(1 - 0.05 / (2 n)); WL119B's 2.73 is z_fw(8))."""
import math
from statistics import NormalDist

ADQ, INA, PRL, NEV = 'ADEQUATE', 'INADEQUATE', 'PRECISION_LIMITED', 'NOT_EVALUABLE'
SUP, CON, NSUP, INC, NEVL, NRUN = 'SUPPORTED', 'CONDITIONAL', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_EVALUABLE', 'NOT_RUN'
GATED = [('S_V0', 'receiver_minus_caustic'), ('S_VCS', 'floor_caustic'), ('S_VCC', 'ceiling')]
CAUSTIC = ('S_VCS', 'floor_caustic')
LENS_VIEWS = ('LZ_V0', 'LZ_VCL')
THROUGH_ROIS = [('LZ_VTL', 'through_focal'), ('LZ_P_VTL', 'through_focal')]
LEVELS = (1, 2, 4, 8)
G_ARMS = ['SA_coarse_m1', 'SA_coarse_m4', 'SA_spr_m1', 'SA_spr_m4', 'SA_f8_m1', 'SA_f8_m4', 'SA_coarse_m16', 'SA_spr_m16']
MAP_ARMS = ['m1_coarse_m1', 'm1_coarse_m4', 'm1_spr_m1', 'm1_spr_m4', 'm1_f8_m4', 'm0_coarse_m1', 'm0_spr_m4']
LENS_G = ['SA_L72_m1', 'SA_L72_m4', 'SA_L72x4_m1', 'SA_L72x4_m4']
LENS_MAPS = ['m1_L72_m1', 'm1_L72_m4', 'm1_L72x4_m1', 'm1_L72x4_m4', 'm0_L72_m1', 'm0_L72x4_m4']
REUSE_MAPS_SPH = ['m1_coarse_m4', 'm1_spr_m4']
REUSE_MAPS_LENS = ['m1_L72_m4', 'm1_L72x4_m4']
S_G_MAX = 524288 * 3 * 4          # bytes of the largest tested sphere G (f8_m4 / spr_m16: 524,288 states x RGB float32)
RAY_BUDGET = 0.25                 # H_EFF: added OCQ rays per camera sample <= 0.25 x the camera estimator's rays per pixel-sample
COMPOSE_MARGIN = 0.02             # H_COMPOSE (c): E1 input error <= the opaque-sender gather's error + 0.02 (non-inferiority, CI)
CLASS2_SHARE_MIN = 0.01           # WL119B materiality of a ROI
FW_ALPHA = 0.05
CONTRACT_E = 0.005
CONTRACT_SSQ = 1e-4               # WL119B signed_sq floor (0.01 ** 2)
ORDER = {NSUP: 0, NEVL: 1, INC: 1, NRUN: 1, CON: 2, SUP: 3}


def z_fw(n_tests):
    """Bonferroni two-sided z for n_tests at familywise FW_ALPHA (z_fw(8) = 2.734, WL119B's contract z)."""
    return float(NormalDist().inv_cdf(1.0 - FW_ALPHA / (2.0 * max(int(n_tests), 1))))


def st(rows, key, arm):
    r = rows.get(key, {}).get(arm)
    return r['state'] if r else NEV


def all_adq(rows, keys, arm):
    return bool(keys) and all(st(rows, k, arm) == ADQ for k in keys)


def any_ina(rows, keys, arm):
    return any(st(rows, k, arm) == INA for k in keys)


def material(rows, key, cls=2):
    """The (view, ROI) carries a material class-`cls` share of the camera's R1 HIGH (>= CLASS2_SHARE_MIN)."""
    r = rows.get(key)
    s = r.get(f'_class{cls}_share_of_HIGH') if r else None
    return s is not None and math.isfinite(s) and s >= CLASS2_SHARE_MIN


def _fin(*v):
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def contract(row, z):
    """Correctness contract of a comparison row (signed and energy tests at z): True / False, or None when not evaluable (missing row
    or non-finite statistics, e.g. a ROI without signal)."""
    if not row or not _fin(row.get('eps'), row.get('signed_sq'), row.get('signed_sq_se'), row.get('energy_ratio'), row.get('energy_se')):
        return None
    s_ok = abs(row['signed_sq']) <= max(z * row['signed_sq_se'], CONTRACT_SSQ)
    e_ok = abs(row['energy_ratio'] - 1.0) <= CONTRACT_E + z * row['energy_se']
    return bool(s_ok and e_ok)


def ref_ok(rows, key):
    """The (view, ROI)'s reference is qualified: analyze120 stores the reference-contract outcome in rows[key]['_ref_ok'] (pt120 vs the
    camera's own R1 class-2 HIGH on the same reads, familywise z; for new fixture-views also Q vs P).  None = not evaluable (a ROI below
    the launch-jackknife support: < 20 full 8 x 8 blocks or < 2 launches per seed)."""
    r = rows.get(key)
    return r.get('_ref_ok') if r else None


def jackknife_row(row):
    """The row's SE is the launch jackknife (>= 20 full 8 x 8 blocks and >= 2 launches per seed): the support on which the WL119B
    contract tests are defined.  Rows below it use the masked-pixel block bootstrap and stay descriptive in the contract scans."""
    return bool(row) and str(row.get('se_kind', '')).startswith('launch_jackknife')


# ------------------------------------------------------------------------------------------------ Stage B gate and optical adequacy
def b_gate(contract_all_pass, rows):
    """Stage B gate (one candidate: a failure on any fixture stops it): every contract test passes (B/contract.json 'all_pass') and, on
    every gated ROI, O (ocq_x vs pt120), pt120 vs WL119B pt ('pt120_vs_pt') and pt120 vs the camera's R1 class-2 HIGH ('pt120_vs_cam')
    satisfy the correctness contract at z_fw(3 contracts x 2 tests x 3 ROIs).  A missing or non-evaluable contract fails the gate.
    cause: 'semantics' (a contract test or O failed) or 'reference' (only a reference contract failed: the exact read is not qualified,
    so O cannot be judged)."""
    z = z_fw(2 * 3 * len(GATED))
    per = {}
    for k in GATED:
        r = rows.get(k, {})
        per[f'{k[0]}:{k[1]}'] = {c: contract(r.get(c), z) for c in ('ocq_x', 'pt120_vs_pt', 'pt120_vs_cam')}
    ok = bool(contract_all_pass) and all(v is True for d in per.values() for v in d.values())
    sem_fail = (not contract_all_pass) or any(d['ocq_x'] is not True for d in per.values())
    cause = None if ok else ('semantics' if sem_fail else 'reference')
    return {'pass': ok, 'contract_tests': bool(contract_all_pass), 'z': z, 'per_roi': per, 'cause': cause}


def o_contract_scan(rows):
    """O (ocq_x vs pt120) on every material (view, ROI) whose O row has launch-jackknife statistics and whose reference is qualified
    (_ref_ok True), at z_fw(2 x the number of such rows).  Material ROIs below the jackknife support, or with an unqualified reference,
    are listed as not scanned (descriptive).  Returns {'z', 'n', 'rows', 'failed', 'not_scanned', 'ok': bool or None (no row)}."""
    mat = [k for k in rows if material(rows, k) and rows[k].get('ocq_x')]
    keys = [k for k in mat if jackknife_row(rows[k]['ocq_x']) and ref_ok(rows, k) is True and contract(rows[k]['ocq_x'], 1.0) is not None]
    z = z_fw(2 * len(keys))
    failed = [f'{k[0]}:{k[1]}' for k in keys if contract(rows[k]['ocq_x'], z) is False]
    return {'z': z, 'n': len(keys), 'rows': [f'{k[0]}:{k[1]}' for k in keys], 'failed': failed,
            'not_scanned': [f'{k[0]}:{k[1]}' for k in mat if k not in keys], 'ok': (not failed) if keys else None}


def label_optical(bg, oscan, h_map_label, rows=None):
    """Optical representation adequacy, in this order: NOT_SUPPORTED iff the Stage B gate fails for semantics (a contract test or O on a
    gated ROI) or O fails its contract on a scanned ROI (o_contract_scan; a measured failure is not hidden by a reference-only gate
    failure); NOT_EVALUABLE iff the gate fails only on a reference contract, or no ROI is scanned; SUPPORTED iff H_MAP is SUPPORTED (a
    compressed correspondence is adequate where no grid of its storage is); CONDITIONAL iff H_MAP is CONDITIONAL or NOT_SUPPORTED and
    the exact correspondence ocq_x is ADEQUATE on every gated ROI (only exact traversal is adequate); INCONCLUSIVE otherwise (H_MAP
    unresolved, or ocq_x not shown adequate).  A reference failure on a non-gated ROI only removes that ROI from the scan (descriptive)."""
    if not bg['pass'] and bg.get('cause') != 'reference':
        return NSUP
    if oscan['ok'] is False:
        return NSUP
    if not bg['pass'] or oscan['ok'] is None:
        return NEVL
    if h_map_label == SUP:
        return SUP
    if h_map_label in (CON, NSUP) and all_adq(rows or {}, GATED, 'ocq_x'):
        return CON
    return INC


# ------------------------------------------------------------------------------------------------ H_MAP
def h_map(rows, storage, diffs):
    """H_MAP (common exact-external input; object-local storage only: the map's or the grid's own stored values): compressed
    correspondence (maps) vs radiance grid (G).  diffs[(G, map)] = paired floor-caustic difference e[G] - e[map] {delta, ci95}.
    SUPPORTED iff a map c with storage(c) <= S_G_MAX and storage(c) < the smallest storage of a G that is ADEQUATE on every gated ROI is
    itself ADEQUATE on every gated ROI, and every G of storage >= storage(c) that is not ADEQUATE on every gated ROI has its floor-caustic
    difference CI above 0.  CONDITIONAL iff no such map, but a map c with storage(c) <= S_G_MAX has the CI above 0 against every G of
    storage >= storage(c) (strict improvement without adequacy), or some map is ADEQUATE on every gated ROI only above S_G_MAX.
    NOT_SUPPORTED iff every map with storage <= S_G_MAX is dominated: some G of storage <= storage(map) has the CI upper bound <= 0 (a
    grid of equal or smaller storage is at least as good).  INCONCLUSIVE otherwise (e.g. a frontier crossing).  NOT_EVALUABLE without map
    rows on the gated ROIs.  Precedence where conditions overlap: SUPPORTED, then CONDITIONAL, then NOT_SUPPORTED (a map adequate only
    above S_G_MAX gives CONDITIONAL even if every map within S_G_MAX is dominated)."""
    if not any(c in rows.get(k, {}) for c in MAP_ARMS for k in GATED):
        return NEVL, {'why': 'no map rows on the gated ROIs'}
    g_adq = [g for g in G_ARMS if g in storage and all_adq(rows, GATED, g)]
    s_g_adq = min([storage[g] for g in g_adq], default=float('inf'))
    why = {'G_adequate_all_gated': g_adq, 'maps': {}}
    best_sup, best_con = None, None
    dominated_all = True; any_small = False
    for c in MAP_ARMS:
        if c not in storage:
            continue
        sc = storage[c]
        bigger = [g for g in G_ARMS if g in storage and storage[g] >= sc]
        smaller = [g for g in G_ARMS if g in storage and storage[g] <= sc]
        better_than = {g: bool(diffs.get((g, c)) and diffs[(g, c)]['ci95'][0] > 0) for g in bigger}
        dominated_by = [g for g in smaller if diffs.get((g, c)) and diffs[(g, c)]['ci95'][1] <= 0]
        adq = all_adq(rows, GATED, c)
        beats_bigger_non_adq = bool(bigger) and all(better_than[g] or all_adq(rows, GATED, g) for g in bigger)
        improves = bool(bigger) and all(better_than.values())
        why['maps'][c] = {'storage': sc, 'adequate_all_gated': adq, 'states': {f'{v}:{r}': st(rows, (v, r), c) for v, r in GATED},
                          'better_than_bigger_G': better_than, 'dominated_by_smaller_G': dominated_by}
        if sc <= S_G_MAX:
            any_small = True
            if not dominated_by:
                dominated_all = False
        if adq and sc <= S_G_MAX and sc < s_g_adq and beats_bigger_non_adq:
            best_sup = best_sup or c
        elif (improves and sc <= S_G_MAX) or (adq and sc > S_G_MAX):
            best_con = best_con or c
    if best_sup:
        lab = SUP
    elif best_con:
        lab = CON
    elif any_small and dominated_all:
        lab = NSUP
    else:
        lab = INC
    why['decisive_map'] = best_sup or best_con
    return lab, why


def h_map_practical(rows, storage, decisive):
    """Brief question 3 for the compressed representation: does the H_MAP improvement survive a practical external field?  For the
    H_MAP-decisive map c: SUPPORTED iff its practical arm c_S<l> (the map with the room field at level l) is ADEQUATE on every gated ROI
    at some level l with storage(c_S<l>) (map + slot-form room refinement) <= S_G_MAX; CONDITIONAL iff adequate on every gated ROI only
    above S_G_MAX; NOT_SUPPORTED iff at every evaluated level the practical arm is INADEQUATE on some gated ROI; NOT_EVALUABLE iff there
    is no decisive map or no practical arm of it; INCONCLUSIVE otherwise."""
    if not decisive:
        return NEVL, {'why': 'no H_MAP-decisive map'}
    arms = [f'{decisive}_S{l}' for l in LEVELS if f'{decisive}_S{l}' in storage and any(f'{decisive}_S{l}' in rows.get(k, {}) for k in GATED)]
    why = {'map': decisive, 'states': {a: {f'{v}:{r}': st(rows, (v, r), a) for v, r in GATED} for a in arms},
           'storage': {a: storage[a] for a in arms}}
    if not arms:
        return NEVL, dict(why, why='no practical arm of the decisive map')
    adq = [a for a in arms if all_adq(rows, GATED, a)]
    if any(storage[a] <= S_G_MAX for a in adq):
        return SUP, dict(why, config=min((storage[a], a) for a in adq if storage[a] <= S_G_MAX)[1])
    if adq:
        return CON, why
    if all(any_ina(rows, GATED, a) for a in arms):
        return NSUP, why
    return INC, why


# ------------------------------------------------------------------------------------------------ input / output sufficiency
def input_sufficiency(rows):
    """Exact correspondence with the external field at room level l (ocq_S<l>).  SUPPORTED iff ocq_S1 (the ECRO 25 cm layout) is
    ADEQUATE on every gated ROI; CONDITIONAL (relocated: the external field must be refined) iff only a refined level (2, 4 or 8) is;
    NOT_SUPPORTED iff no level is and every level is INADEQUATE on some gated ROI; INCONCLUSIVE otherwise.  Returns (label, l* = the
    smallest adequate level or None, states)."""
    lv = [l for l in LEVELS if all_adq(rows, GATED, f'ocq_S{l}')]
    states = {f'ocq_S{l}': {f'{v}:{r}': st(rows, (v, r), f'ocq_S{l}') for v, r in GATED} for l in LEVELS}
    if 1 in lv:
        return SUP, 1, states
    if lv:
        return CON, min(lv), states
    if all(any_ina(rows, GATED, f'ocq_S{l}') for l in LEVELS):
        return NSUP, None, states
    return INC, None, states


def combine(*labels):
    """The weakest of several labels (NOT_SUPPORTED < NOT_EVALUABLE / INCONCLUSIVE < CONDITIONAL < SUPPORTED; NOT_EVALUABLE before
    INCONCLUSIVE at equal rank)."""
    ls = list(labels)
    if NSUP in ls:
        return NSUP
    for x in (NEVL, INC):
        if x in ls:
            return x
    return CON if CON in ls else SUP


def output_sufficiency(inp_label, rows):
    """Output field = (1) the dielectric surface's own outgoing radiance, produced by correspondence from the external field (= input
    sufficiency) and (2) dielectric-mediated light at magnified receivers: the through-lens class-1 reads on THROUGH_ROIS (F4c-type
    receivers), which keep the external room layout.  Part (2): NOT_EVALUABLE unless both through ROIs are class-1 material and their
    class-1 reference (c1_pt1 vs the camera's R1 class-1 HIGH, '_ref1_ok') is qualified; SUPPORTED iff c1_S1 is ADEQUATE on both;
    CONDITIONAL iff c1_S4 or c1_S8 is ADEQUATE on both (refined cells); NOT_SUPPORTED iff each refined level (c1_S4 and c1_S8) is
    INADEQUATE on at least one through ROI (so no refined level is adequate on both); INCONCLUSIVE otherwise.  The label is the weaker
    of (1) and (2) (combine).  c1_Ddd*: descriptive attribution of the dielectric-direct (F4c) part."""
    ks = THROUGH_ROIS
    if not all(material(rows, k, 1) and rows.get(k, {}).get('_ref1_ok') is True for k in ks):
        p2 = NEVL
    elif any_ina(rows, ks, 'c1_S4') and any_ina(rows, ks, 'c1_S8'):
        p2 = NSUP
    elif all_adq(rows, ks, 'c1_S1'):
        p2 = SUP
    elif all_adq(rows, ks, 'c1_S4') or all_adq(rows, ks, 'c1_S8'):
        p2 = CON
    else:
        p2 = INC
    return combine(inp_label, p2), p2


# ------------------------------------------------------------------------------------------------ quality-cost
def practical_arms(storage, maps_stopped=False):
    """The practical configurations: ocq_S<l> (exact traversal, kind 'exact') and <map>_S<l> (kind 'map'; excluded when the maps were
    stopped by STOP_MAP), as (arm, kind)."""
    out = []
    for a in storage:
        if a.startswith('ocq_S') and not a.startswith(('ocq_Sd', 'ocq_Sdd')):
            out.append((a, 'exact'))
        elif a.startswith(('m1_', 'm0_')) and '_S' in a and not maps_stopped:
            out.append((a, 'map'))
    return out


def h_eff(rows, storage, costs, frontier, maps_stopped=False):
    """Quality-cost of a practical configuration (practical_arms).  storage[a] = the extra persistent bytes beyond the existing 25 cm
    ECRO room tables: the refined room field in the ECRO slot form ((l^2 - 1) x 576 cells x 64 bins x RGB float32) plus the map's bytes.
    costs['ray_ok'][kind]: True iff the added rays per camera sample <= RAY_BUDGET x the camera estimator's own rays per pixel-sample on
    every bench view (None: not measured).  frontier['dominates']: True iff for every G some practical configuration of storage <= the
    G's has the paired floor-caustic difference e[G] - e[config] (metric_diff against pt120 on S_VCS) with its 95 % CI above 0.
    SUPPORTED iff some practical configuration is ADEQUATE on every gated ROI with storage <= S_G_MAX, storage < the smallest storage of
    a G that is ADEQUATE on every gated ROI, and ray_ok[kind] True.  NOT_EVALUABLE iff an adequate configuration meets the storage
    bounds but its ray cost was not measured.  CONDITIONAL iff an adequate configuration exceeds a cost bound, or none is adequate but
    the practical frontier dominates G.  NOT_SUPPORTED otherwise.  why['cause'] (the Phase-1 blocker): 'computational cost' only when an
    adequate configuration fails a cost bound; 'external-field sufficiency' when every evaluated practical configuration (one with rows on
    the gated ROIs) is INADEQUATE on some gated ROI; 'unresolved physical evidence (H_EFF)' when none is adequate without that."""
    g_adq = [g for g in G_ARMS if g in storage and all_adq(rows, GATED, g)]
    s_g_adq = min([storage[g] for g in g_adq], default=float('inf'))
    ray_ok = costs.get('ray_ok') or {}
    prac = practical_arms(storage, maps_stopped)
    cand = sorted((storage[a], a, kind) for a, kind in prac if all_adq(rows, GATED, a))
    why = {'adequate_practical': [(a, sb, kind) for sb, a, kind in cand], 'G_adequate_all_gated': g_adq, 'ray_ok': ray_ok,
           'frontier': frontier, 'maps_stopped': maps_stopped}
    stor_ok = [(sb, a, kind) for sb, a, kind in cand if sb <= S_G_MAX and sb < s_g_adq]
    for sb, a, kind in stor_ok:
        if ray_ok.get(kind) is True:
            return SUP, dict(why, config=a, extra_bytes=sb, cause=None)
    if any(ray_ok.get(kind) is None for _, _, kind in stor_ok):
        return NEVL, dict(why, why='an adequate configuration meets the storage bounds but its ray cost was not measured',
                          cause='unresolved physical evidence (H_EFF: ray cost not measured)')
    if cand:
        return CON, dict(why, config=cand[0][1], extra_bytes=cand[0][0], why='adequate but a cost bound fails', cause='computational cost')
    ev = [a for a, _ in prac if any(a in rows.get(k, {}) for k in GATED)]
    all_ina = bool(ev) and all(any_ina(rows, GATED, a) for a in ev)
    cause = 'external-field sufficiency (no practical configuration adequate)' if all_ina else 'unresolved physical evidence (H_EFF)'
    if frontier.get('dominates'):
        return CON, dict(why, why='no adequate practical configuration; the practical floor-caustic frontier dominates G', cause=cause)
    return NSUP, dict(why, why='no adequate practical configuration and no dominance', cause=cause)


# ------------------------------------------------------------------------------------------------ reuse
def _pairs_judge(rows, pairs):
    """pairs: [(new key, canonical key, [arms])].  A pair-arm is evaluable when both keys are material and reference-qualified and
    the canonical arm is ADEQUATE; it is held (new ADEQUATE), degraded (new INADEQUATE) or unresolved (otherwise)."""
    held, degr, unres, skipped = [], [], [], []
    for new, ref, arms in pairs:
        for a in arms:
            tag = (f'{new[0]}:{new[1]}', a)
            if not (material(rows, new) and material(rows, ref)) or ref_ok(rows, new) is not True or ref_ok(rows, ref) is not True:
                skipped.append(tag + ('immaterial or reference not qualified',)); continue
            s_ref, s_new = st(rows, ref, a), st(rows, new, a)
            if s_ref != ADQ:
                skipped.append(tag + (f'canonical {s_ref}',)); continue
            (held if s_new == ADQ else degr if s_new == INA else unres).append(tag)
    if degr:
        lab = NSUP
    elif held and not unres:
        lab = SUP
    elif not held and not unres:
        lab = NEVL
    else:
        lab = INC
    return lab, {'held': held, 'degraded': degr, 'unresolved': unres, 'skipped': skipped}


def lens_rois(rows, views=LENS_VIEWS):
    """The lens decision ROIs: every material (class-2 share >= 0.01) ROI of the given lens views whose reference row has launch-jackknife
    statistics (>= 20 full 8 x 8 blocks, >= 2 launches per seed: the support of the reference contract and of the three-state rule
    without the bootstrap support gate) (mechanical: no ROI selection).  Material ROIs below that support are reported as excluded."""
    return sorted(k for k in rows if k[0] in views and material(rows, k) and jackknife_row(rows[k].get('pt120_vs_cam')))


def lens_rois_excluded(rows, views=LENS_VIEWS):
    return sorted(f'{k[0]}:{k[1]}' for k in rows if k[0] in views and material(rows, k) and not jackknife_row(rows[k].get('pt120_vs_cam')))


REUSE_MARGIN = 0.01               # H_REUSE: e[reused map] - e[the same map rebuilt in the new scene] <= 0.01 (paired CI upper bound)


def h_reuse(rows, l_star, contract_tests, reuse_pairs):
    """Optical-state reuse without rebuild (the brief's H_REUSE / question 8: can the object-local optical state be retained while the
    external transport is updated?).  The decisive comparison is reused vs rebuilt state, so that a configuration-dependent adequacy of
    the representation itself is not counted as a reuse failure.
    (1) State level: Stage B T7 (rigid translation and rotation: map plumbing through the transforms, exact enumeration in the moved and
    rotated scenes) and T11 (a map rebuilt at the moved pose equals the transformed canonical map) pass.  Source changes: the map holds
    no source information by construction (built from the object's own traversal; no emitter enters it; OCQ reads are linear in the
    sources, T8).
    (2) Scene level, translated configurations: reuse_pairs[(view, ROI, arm)] = the paired difference e[arm] - e[rb_arm] on the same
    camera reads (metric_diff against pt120) between the canonical-pose map used through the rigid transform and the same map rebuilt in
    the translated scene, on every material, reference-qualified ROI of S_moved_V0 and LZ_moved_VCL (a rebuilt map is not definable for
    the rotated lens, whose rotation rests on T7).
    SUPPORTED iff (1) and every pair's CI upper bound <= REUSE_MARGIN, with at least one evaluable pair on each translated object
    (S_moved_V0 and LZ_moved_VCL); NOT_SUPPORTED iff (1) fails or some pair's CI lower bound > REUSE_MARGIN; NOT_EVALUABLE iff an object
    has no evaluable pair; INCONCLUSIVE otherwise.  (Under STOP_MAP the maps are stopped and H_REUSE, which concerns the stored maps, is
    NOT_RUN.)
    Descriptive (no label effect): label preservation of the reused state at new configurations, judged by _pairs_judge (every
    evaluable pair-arm, both ROIs material and reference-qualified, canonical ADEQUATE, stays ADEQUATE): source (the reuse maps and
    ocq_S<l*> at the held-out lights: S_V0_l128 / l129 receiver - caustic vs S_V0, S_ZC_l128 / l129 floor caustic vs S_VCS), rigid
    (S_moved_V0, LZ_moved_VCL, LZ_rot_VCL vs the canonical views) and external geometry (LZ_P_V0 vs LZ_V0): a change there measures how
    the representation's adequacy depends on the configuration, which reuse cannot remove."""
    l = l_star
    src_arms = REUSE_MAPS_SPH + ([f'ocq_S{l}'] if l else [])
    src = []
    for li in (128, 129):
        src += [((f'S_V0_l{li}', 'receiver_minus_caustic'), ('S_V0', 'receiver_minus_caustic'), src_arms),
                ((f'S_ZC_l{li}', 'floor_caustic'), ('S_VCS', 'floor_caustic'), src_arms)]
    rig = [(('S_moved_V0', 'receiver_minus_caustic'), ('S_V0', 'receiver_minus_caustic'), REUSE_MAPS_SPH)]
    for v in ('LZ_moved_VCL', 'LZ_rot_VCL'):
        for (_, roi) in lens_rois(rows, ('LZ_VCL',)):
            rig.append(((v, roi), ('LZ_VCL', roi), REUSE_MAPS_LENS))
    ext = [(('LZ_P_V0', roi), ('LZ_V0', roi), REUSE_MAPS_LENS + ([f'ocq_S{l}'] if l else [])) for (_, roi) in lens_rois(rows, ('LZ_V0',))]
    ls, ws = _pairs_judge(rows, src)
    lr, wr = _pairs_judge(rows, rig)
    le, we = _pairs_judge(rows, ext)
    t_ok = bool(contract_tests.get('T7', {}).get('pass') and contract_tests.get('T11', {}).get('pass'))
    pairs = {f'{v}:{roi}:{a}': d for (v, roi, a), d in (reuse_pairs or {}).items()
             if d and _fin(*(d.get('ci95') or [None, None]))}
    why = {'T7_T11': t_ok, 'reused_minus_rebuilt': pairs, 'margin': REUSE_MARGIN, 'l_star': l,
           'label_preservation_descriptive': {'source': (ls, ws), 'rigid': (lr, wr), 'external': (le, we)}}
    worse = [k for k, d in pairs.items() if d['ci95'][0] > REUSE_MARGIN]
    why['worse_than_rebuilt'] = worse
    per_obj = {v: sum(1 for k in pairs if k.startswith(v + ':')) for v in ('S_moved_V0', 'LZ_moved_VCL')}
    why['pairs_per_object'] = per_obj
    why['causes'] = ['optical representation (reuse)'] if (not t_ok or worse) else []
    if not t_ok or worse:
        return NSUP, why
    if not all(per_obj.values()):
        return NEVL, why
    if all(d['ci95'][1] <= REUSE_MARGIN for d in pairs.values()):
        return SUP, why
    return INC, why


# ------------------------------------------------------------------------------------------------ composition
def h_compose(inp_label, e1):
    """Composition with a learned external operator.  (a) Structural premise (not a runtime test): the deployment-form OCQ read is one
    geometric external ray per sampled branch plus a lookup of the external representation (bench120 OCQ_x / OCQ_m1); it reconstructs
    no external higher-order transport.  (b) input sufficiency SUPPORTED or CONDITIONAL.  (c) the correspondence-native first-event input
    of the external operator, Cpush at the declared deployable budget (NPUSH_D light-object pairs per light, single realisation, scored
    as full error against the dense reference like the control) is non-inferior to ECRO's own state-ray gather for opaque senders (opq8):
    for the sphere and the lens, at the patch and the (patch, bin) level over the room patches, the paired bootstrap-over-lights 95 % CI
    upper bound of e[Cpush_D] - e[opq8] <= COMPOSE_MARGIN.  (c) fails iff some CI lower bound > COMPOSE_MARGIN; else unresolved.
    e1[obj]['Cpush_D-opq8|room|<lev>'] = {delta, ci95}.  SUPPORTED iff (b) and (c); CONDITIONAL iff (b) and (c) fails; NOT_SUPPORTED iff
    input sufficiency is NOT_SUPPORTED; NOT_EVALUABLE iff (b) holds and the E1 result of an object is missing; INCONCLUSIVE otherwise
    (C8, Cpush at 2^22 pairs and the binned senders are descriptive).  Under STOP_INPUT the stage after GATE1 did not run and the label
    is NOT_RUN (likewise output sufficiency, H_EFF, H_REUSE and lens transfer)."""
    ds = {}
    for obj in ('sph', 'lens'):
        for lev in ('patch', 'bin'):
            ds[f'{obj}|{lev}'] = (e1.get(obj) or {}).get(f'Cpush_D-opq8|room|{lev}')
    if any(v is None or not _fin(*v.get('ci95', [None, None])) for v in ds.values()):
        c = 'missing'
    elif all(v['ci95'][1] <= COMPOSE_MARGIN for v in ds.values()):
        c = True
    elif any(v['ci95'][0] > COMPOSE_MARGIN for v in ds.values()):
        c = False
    else:
        c = None
    why = {'input': inp_label, 'c': c, 'diffs': ds}
    if inp_label == NSUP:
        return NSUP, why
    if inp_label not in (SUP, CON):
        return (NEVL if inp_label == NEVL else INC), why
    if c == 'missing':
        return NEVL, why
    if c is True:
        return SUP, why
    if c is False:
        return CON, why
    return INC, why


# ------------------------------------------------------------------------------------------------ lens transfer
def lens_transfer(rows, l_star, storage, oscan, maps_stopped=False):
    """Q6 on the lens, over the lens decision ROIs (lens_rois: every material ROI of LZ_V0 and LZ_VCL with launch-jackknife support;
    material ROIs below it are excluded and listed):
    (i) the practical arm ocq_S<l*> (l* from the sphere's input sufficiency) is ADEQUATE on every lens ROI;
    (ii) storage-matched map advantage: a lens map m with storage(m) <= the largest lens G storage is ADEQUATE on every lens ROI while no
    lens G of storage >= storage(m) is ADEQUATE on every lens ROI (not counted when the maps were stopped by STOP_MAP).
    Order: NOT_SUPPORTED iff O fails its contract on a lens ROI (cause: optical); NOT_EVALUABLE iff there is no lens ROI or l* is None;
    NOT_SUPPORTED iff ocq_S<l*> is INADEQUATE on a reference-qualified lens ROI (cause: external field); NOT_EVALUABLE iff a lens ROI's
    reference is not qualified; SUPPORTED iff (i) and (ii); CONDITIONAL iff (i) without (ii); INCONCLUSIVE otherwise."""
    ks = lens_rois(rows)
    why = {'lens_rois': [f'{v}:{r}' for v, r in ks], 'excluded_below_jackknife_support': lens_rois_excluded(rows), 'l_star': l_star}
    o_fail = [k for k in why['lens_rois'] if k in oscan.get('failed', [])]
    if o_fail:
        return NSUP, dict(why, cause='optical representation (lens)', O_failed=o_fail)
    if not ks or l_star is None:
        return NEVL, why
    arm = f'ocq_S{l_star}'
    qual = [k for k in ks if ref_ok(rows, k) is True]
    if any_ina(rows, qual, arm):
        return NSUP, dict(why, cause='external-field sufficiency (lens)', states={f'{v}:{r}': st(rows, (v, r), arm) for v, r in ks})
    if len(qual) < len(ks):
        return NEVL, dict(why, ref_ok={f'{v}:{r}': ref_ok(rows, (v, r)) for v, r in ks})
    i_ok = all_adq(rows, ks, arm)
    s_l_max = max([storage[g] for g in LENS_G if g in storage], default=0)
    g_adq = [g for g in LENS_G if g in storage and all_adq(rows, ks, g)]
    m_ok = [] if maps_stopped else [m for m in LENS_MAPS if m in storage and storage[m] <= s_l_max and all_adq(rows, ks, m)
                                    and not any(storage[g] >= storage[m] for g in g_adq)]
    ii = bool(m_ok)
    why.update({'input_arm_adequate': i_ok, 'lens_maps_storage_matched_adequate': m_ok, 'lens_G_adequate': g_adq, 'S_L_MAX': s_l_max})
    if i_ok and ii:
        return SUP, why
    if i_ok:
        return CON, why
    return INC, why


# ------------------------------------------------------------------------------------------------ Phase 1
REQUIRED = {'optical': {SUP}, 'H_MAP': {SUP}, 'H_MAP_practical': {SUP}, 'input': {SUP, CON}, 'output': {SUP, CON}, 'H_EFF': {SUP},
            'H_REUSE': {SUP}, 'H_COMPOSE': {SUP}, 'lens': {SUP, CON}}
CATEGORY = {'optical': 'optical representation', 'H_MAP': 'optical representation',
            'H_MAP_practical': 'external-field sufficiency (compressed map with a practical field)', 'input': 'external-field sufficiency',
            'output': 'external-field sufficiency (output: through-lens receivers)', 'H_EFF': 'computational cost',
            'H_REUSE': 'optical representation (reuse)', 'H_COMPOSE': 'composition', 'lens': 'optical representation (lens)'}


def phase1(L, why=None):
    """Phase 1 gate (brief question 12 and the completion question).  Demonstrated iff optical SUPPORTED, H_MAP SUPPORTED, H_MAP_practical
    SUPPORTED (the decisive compressed map stays adequate with a practical field within the storage bound: exact traversal alone cannot
    carry the gate), input and output sufficiency SUPPORTED or CONDITIONAL (CONDITIONAL = a relocated resolution requirement, listed under
    'relocations'), H_EFF SUPPORTED, H_REUSE SUPPORTED, H_COMPOSE SUPPORTED and lens transfer SUPPORTED or CONDITIONAL (CONDITIONAL: no
    storage-matched lens-map advantage, listed under 'caveats').  Failing labels name a blocker category: a measured cause where the
    rule records one (H_EFF: computational cost only when an adequate configuration fails a cost bound; H_REUSE; lens), otherwise the
    label's category for NOT_SUPPORTED / CONDITIONAL-where-SUPPORTED-is-required and 'unresolved physical evidence (<label>)' for
    INCONCLUSIVE / NOT_EVALUABLE.  Derived labels name no blocker of their own: H_MAP_practical when H_MAP has no decisive map, and
    optical when its failure comes only from H_MAP (H_MAP names it).  NOT_RUN labels are listed under 'not_run' and name no blocker."""
    why = why or {}
    fail = [k for k, s in REQUIRED.items() if L.get(k) not in s]
    blockers, not_run = set(), []
    for k in fail:
        lab = L.get(k)
        if lab == NRUN:
            not_run.append(k)
        elif k == 'H_MAP_practical' and 'H_MAP' in fail and not why.get('decisive_map'):
            continue
        elif k == 'optical' and lab in (CON, INC) and 'H_MAP' in fail:
            continue
        elif k == 'H_EFF' and why.get('H_EFF_cause'):
            blockers.add(why['H_EFF_cause'])
        elif k == 'optical' and lab == NEVL and why.get('optical_cause') == 'reference':
            blockers.add('unresolved physical evidence (reference not qualified)')
        elif lab in (INC, NEVL, None):
            blockers.add(f'unresolved physical evidence ({k})')
        elif k == 'H_REUSE' and why.get('H_REUSE_causes'):
            blockers.update(why['H_REUSE_causes'])
        elif k == 'lens' and why.get('lens_cause'):
            blockers.add(why['lens_cause'])
        else:
            blockers.add(CATEGORY[k])
    reloc = []
    if L.get('input') == CON:
        reloc.append(f'external room field refined to level {why.get("l_star")} (sub-cells of the 25 cm ECRO cells)')
    if L.get('output') == CON:
        reloc.append('through-lens receivers need refined room cells')
    caveats = ['no storage-matched lens-map advantage (lens transfer CONDITIONAL)'] if L.get('lens') == CON else []
    return {'demonstrated': not fail, 'failing': fail, 'blockers': sorted(blockers), 'not_run': not_run, 'relocations': reloc,
            'caveats': caveats}
