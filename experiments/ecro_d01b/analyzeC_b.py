"""WL119B (D01B) Stage C analysis: source information sufficiency and excursion attribution (CPU / numpy).
  python analyzeC_b.py ROOT     -> ROOT/C/stageC.json
Frozen rules: protocol/d01b.json stage_C. Reads the Stage C job outputs (srcan_*, ridge_*, collide_*, colv_*, f2_sph, rough, op_*,
linpair_sph) and E/r2o_* (glass first-event gather floor); decides C.1 qualification, H_SRC, H_EXC, the S2 encoding, the locality
necessity and the Stage E triggers.
  C.1 (copied from srcan_b): its q90_null plugs single-difference variance estimates ((FA - FB)^2 / 2, (fa - fb)^2 / 2) into the null
      simulation, which inflates it (by up to 3^(1/4) ~= 1.32 for Gaussian noise), and it is not used when q90 <= 0.05 (the per-light
      q90 criterion then passes directly).
  C.2 EXC reproduction: the EXC(s16, Omega_frame) corner's per-light medians (bin and patch q50, flux median) must reproduce WL119A's
      0.523 / 0.206 / 1.075 within the tolerances; otherwise H_EXC is NOT_EVALUABLE and the x1a trigger is blocked (reason recorded).
      The flux median divides by the chain F1_exact instead of WL119A's probe F1, so its distance from 1.075 (0.0076 of the 0.01
      tolerance at the development scale) also carries the per-light difference between those two estimates of F1 (C.1 measures their
      agreement), not only an EXC change.
  H_EXC CONDITIONAL share = 1 - (bin[chain|sconvA|ws] / bin[exc1|s16r0|om])^2 (pooled bin errors: the telescoping end point of the
      execution / measure / estimation steps); the sequential step norms are reported descriptively only.
  C.4 collisions: an information-preserving nonnegative linear response F = T s (T >= 0) with a nonnegative functional g propagates an
      encoding difference into |g.F(a - b)| / (g.F(a + b) / 2) <= max_i |s_a,i - s_b,i| / ((s_a,i + s_b,i) / 2) (plus the absolute
      slack), so a collision shows information loss only beyond that propagation bound; the thresholds use the relative bound (eps_LP,
      eps) and do not add the absolute-slack term, which depends on the unknown T and can be material only for a dim functional
      (infofloor_b's descriptive g_level_quantile, carried into each verification). LP candidates (infofloor_b CANDIDATE_RULE and
      SUPPORT_RULE): status 0 within the support cap (<= 8 lights per side, centres >= 0.4 m apart) and |rel_LP| >= eps_LP + fmin(kind)
      (eps_LP = eps / 2; fmin 0.10 cell, 0.05 patch exitance), ranked by the margin to the verification threshold (|rel_LP| - eps -
      fmin) / fmin (reaching candidates precede in-band ones across kinds); the first 4 (sphere) / 2
      (lens) per eps level are measured in-room (top_<eps>; re-derived here from the stored LP results with infofloor_b.collide_levels).
      VERIFY_RULE: verified iff (i) |delta s| <= eps x level + eps_abs + 2 se_s in every active input cell and (ii) |rel| - 3 se_rel >=
      eps + fmin(kind) (eps = that level's verification eps); SEs from replica-paired differences of the two sides (the per-light seeds
      are shared by both sides and act as common random numbers). Every verification records eps_lp, eps, fmin, the propagation bound
      (eps), the threshold, the margin and lp_reaches_verification_threshold (|rel_LP| >= eps + fmin). A colv file whose lights or
      weights differ from the listed result's side is refused as stale (infofloor_b.colv_mismatch); a measurement with fewer than 2
      replicas or a non-finite SE is recorded as unusable and not counted as measured. LEVEL_STATES_RULE, per eps level in this order:
      'no LP result solved' (n_LP_ok = 0) / 'no LP result reaches materiality' / 'verified' / 'candidates measured, none verified'
      (every listed candidate measured and at least one reaches the verification threshold with its LP excess; a cap-truncated level
      counts as measured, the truncation is recorded) / 'only in-band candidates (LP excess below the verification bound)' (every
      listed candidate measured, all in the band eps_LP + fmin <= |rel_LP| < eps + fmin; n_lp_band recorded) / 'candidates not measured'.
  H_SRC (H_SRC_RULE): NOT_EVALUABLE without C.1 (coarse) or the C.3 floor; SUPPORTED iff a collision verifies at any eps level (each at
      its own threshold eps + fmin; every level's eps <= eps16, recorded as eps_levels_le_eps16) and the C.3 floor (1536 lights,
      unconstrained, noise-corrected) bin-level lower 95 % bound > 0.10; NOT_SUPPORTED iff its upper bound <= 0.10 and every eps
      level's sphere state is 'no LP result reaches materiality' or 'candidates measured, none verified' (NOT_SUPPORTED_STATES; every
      other state leaves the clause open); else INCONCLUSIVE. Inputs, per-level states and the reason in decisions.H_SRC_inputs /
      H_SRC_why; verified_collision_s16 / _any kept.
  S2 encoding and the fine1a trigger need C.1 (coarse) qualified; fine1a also needs the selection confirmed on the confirmation
      chain-set halves (confirmed_on_set2). S2_cell_uniform_encoding (alias S2_information_encoding, its earlier name; srcan_b's
      information_sufficient_encoding, copied into the C5 selections as cell_uniform_sufficient_encoding) is the smallest encoding whose
      converged-source cell-uniform chain predictor (s_conv with W_s) passes the S2 tolerances: an excursion-operator (H_EXC-type)
      quantity, not a source-information statement (H_SRC rests on the C.3 decoder floor and the collisions).
  R2o_gather_floor (alias R2o_binning_floor, its earlier name): descriptive glass first-event gather floor, see r2o_floor."""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import infofloor_b as IF  # noqa: E402   (collision LP constants, candidate rule and per-level candidate lists: one source)

NB = C.NB
STATE_NO_LP = 'no LP result solved'
STATE_NONE = 'no LP result reaches materiality'
STATE_MEASURED = 'candidates measured, none verified'
STATE_BAND = 'only in-band candidates (LP excess below the verification bound)'
STATE_VERIFIED = 'verified'
STATE_NOT_MEASURED = 'candidates not measured'
LEVEL_STATES = (STATE_NO_LP, STATE_NONE, STATE_VERIFIED, STATE_MEASURED, STATE_BAND, STATE_NOT_MEASURED)   # LEVEL_STATES_RULE order
NOT_SUPPORTED_STATES = (STATE_NONE, STATE_MEASURED)          # the collision clause of H_SRC NOT_SUPPORTED
VERIFY_RULE = ("each listed candidate (top_<eps>) is measured in-room per light (stageC_b colverify, 4 replicas; each side is the "
               'LP-weighted superposition of its lights) and verified iff (i) |delta s| <= eps x level + eps_abs + 2 se_s in every active '
               "input cell (eps = the level's full verification eps, eps_abs = the LP's absolute slack) AND (ii) |rel| - 3 se_rel >= eps + "
               'fmin(kind) (the relative propagation bound eps of an information-preserving nonnegative linear response plus the '
               'materiality fmin: 0.10 cell, 0.05 patch exitance; the absolute-slack term of the bound is not added, g_level_quantile '
               'is carried as a descriptive dim-functional flag); SEs from replica-paired differences of the two sides (se_s = std(s_a,r - s_b,r) / '
               'sqrt(nrep), se_rel from (g_a,r - g_b,r): the shared per-light seeds act as common random numbers); every verification '
               'records eps_lp, eps, fmin, the propagation bound, the threshold eps + fmin, the margin |rel| - 3 se_rel - eps - fmin and '
               'lp_reaches_verification_threshold (|rel_LP| >= eps + fmin; false for a listed candidate in the band eps_LP + fmin <= '
               '|rel_LP| < eps + fmin, which verifies only if its in-room |rel| exceeds the LP value); a colv file whose lights or weights '
               "differ from the listed result's side is refused as a stale measurement (infofloor_b.colv_mismatch: delete C/colv_<obj>_* "
               'and re-run the Cver stage); a measurement with fewer than 2 replicas, a non-finite rel / se_rel, or a non-finite delta s / se_s on an active input cell is recorded as unusable and '
               'not counted as measured')
LEVEL_STATES_RULE = (f"per eps level, in this order: '{STATE_NO_LP}' (n_LP_ok = 0: no pruned, support-capped LP of the level solved), "
                     f"'{STATE_NONE}' (LP results solved, none a candidate), '{STATE_VERIFIED}' (a listed candidate verifies), "
                     f"'{STATE_MEASURED}' (every listed candidate measured, none verified, and at least one measured listed candidate's LP "
                     'excess reaches the verification threshold: lp_reaches_verification_threshold, |rel_LP| >= eps + fmin; a cap-truncated '
                     f"level counts as measured, the truncation is recorded), '{STATE_BAND}' (every listed candidate measured, none verified, "
                     'and every one in the band eps_LP + fmin <= |rel_LP| < eps + fmin, where only an in-room |rel| above the LP value can '
                     f"verify; n_lp_band records the level's in-band LP results), '{STATE_NOT_MEASURED}' (a listed candidate's in-room "
                     'measurement is missing or unusable: fewer than 2 replicas, a non-finite rel / se_rel, or a non-finite delta s / se_s on an active input cell)')
H_SRC_RULE = ('NOT_EVALUABLE without C.1 (coarse) or the C.3 floor; SUPPORTED iff a collision verifies at ANY eps level (numerical, '
              "s_conv_noise, s16_precision; each level at its own verification threshold eps_level + fmin; every level's eps <= eps16, "
              'recorded as eps_levels_le_eps16, so a verified pair is indistinguishable within the qualified s16 precision) AND the C.3 '
              'floor (1536 lights, unconstrained, noise-corrected) bin-level lower 95 % bound > 0.10; NOT_SUPPORTED iff the floor upper '
              "bound <= 0.10 AND at every eps level the sphere's collision state is "
              f"'{STATE_NONE}' or '{STATE_MEASURED}' (a cap-truncated level counts as measured: its top candidates by margin, at least "
              'one of which reaches the verification threshold with its LP excess, did not verify; the truncation is recorded); the '
              f"states '{STATE_NO_LP}', '{STATE_BAND}', '{STATE_NOT_MEASURED}' and '{STATE_VERIFIED}' and a missing collide file leave "
              'that clause open; else INCONCLUSIVE (the why names the per-level states, n_LP_ok per level and the cap-truncated levels)')
RULES = {'tol_info': 0.10, 'exc_repro': {'bin': 0.523, 'patch': 0.206, 'flux': 1.075, 'tol_bin': 0.03, 'tol_patch': 0.03, 'tol_flux': 0.01},
         'collision': {'functional_min': IF.COLLIDE_FMIN['cell'], 'patch_exitance_min': IF.COLLIDE_FMIN['patch'], 'sig': 3.0, 's_sig': 2.0,
                       'eps_abs_frac': IF.COLLIDE_EA_FRAC, 'lp_eps_factor': IF.COLLIDE_LP_EPS_FACTOR, 'eps_levels': list(IF.COLLIDE_EPS_LEVELS),
                       'cap_per_eps_level': dict(IF.COLLIDE_CAP), 'support': dict(IF.COLLIDE_SUPPORT), 'candidate_rule': IF.CANDIDATE_RULE,
                       'support_rule': IF.SUPPORT_RULE, 'verification_rule': VERIFY_RULE, 'level_states_rule': LEVEL_STATES_RULE,
                       'level_states': list(LEVEL_STATES), 'not_supported_states': list(NOT_SUPPORTED_STATES)},
         'H_SRC_rule': H_SRC_RULE, 'trigger_main_effect': 0.02,
         'translation_rel_max': 0.01, 'superposition_sig': 2.0, 'exc_partial_share': 0.5}


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def c1(root):
    """C.1 qualification of F1_exact against the WL119A probe replicas, copied from srcan_b (coarse and SPR layouts). The q90_null
    recorded beside q90 is simulated with single-difference variance estimates, which inflates it (up to 3^(1/4) for Gaussian noise);
    it only matters when q90 > 0.05 (at q90 <= 0.05 the per-light q90 criterion passes without it)."""
    out = {}
    for lev, nm in ((1, 'coarse'), (4, 'spr')):
        z = jload(root / 'C' / f'srcan_sph_L{lev}.json')
        if z is None:
            out[nm] = None; continue
        out[nm] = {'qualified': z.get('C1_qualified'), 'metrics': z.get('C1_qualification'), 'rule': z.get('C1_rule'),
                   'q90_null': z.get('C1_q90_null'),
                   'probe_replica_noise_rel_l1': z.get('probe_replica_noise_rel_l1'), 'valid_frac': z.get('valid_frac')}
    return out


def factorial(z):
    """C.2 factorial corners, the EXC reproduction check and the H_EXC share. The reproduction compares per-light medians with WL119A's;
    its flux statistic divides by the chain F1_exact rather than WL119A's probe F1, so the remaining flux margin (0.0024 of 0.01 at the
    development scale) also absorbs the per-light difference between the two F1 estimates."""
    fac = z['C2_factorial']
    corners = {k: {'bin': v['all']['bin']['pooled'], 'bin_ci95': v['all']['bin']['ci95'], 'patch': v['all']['patch']['pooled'],
                   'flux': v['all']['flux']['pooled'], 'heldout_bin': v['heldout']['bin']['pooled'],
                   'bin_q50': v['all']['bin']['q50'], 'patch_q50': v['all']['patch']['q50']} for k, v in fac.items()}
    e = corners.get('exc1|s16r0|om')
    rr = RULES['exc_repro']
    rep = None
    if e:
        # WL119A's 0.523 / 0.206 / 1.075 are medians of per-light values (fitC2_d01.srcenc): compare the same statistic (bin / patch q50;
        # the flux 'pooled' value is already the per-light median)
        rep = {'bin': e['bin_q50'], 'patch': e['patch_q50'], 'flux': e['flux'], 'statistic': 'per-light median (bin / patch q50, flux median)',
               'bin_pooled': e['bin'], 'patch_pooled': e['patch'],
               'ok': bool(abs(e['bin_q50'] - rr['bin']) <= rr['tol_bin'] and abs(e['patch_q50'] - rr['patch']) <= rr['tol_patch']
                          and abs(e['flux'] - rr['flux']) <= rr['tol_flux'])}
    st = z['C2_steps']
    steps = {k: {'norm': v['norm']['pooled'], 'ci95': v['norm']['ci95'], 'inner_over_total': v['inner_over_total']} for k, v in st.items()}
    # descriptive only: the sequential step norms of the EXC(s16, Omega_frame) squared error (realisation: EXC vs chain; measure:
    # Omega_frame -> W_s; source estimation: s16 -> s_conv) and the remaining cell-uniform reconstruction loss (chain|sconvA|ws vs
    # F1_exact); squared step norms are not additive (cross terms), so they do not decide H_EXC
    tot = e['bin'] ** 2 if e else float('nan')
    parts = {'realisation': steps.get('realisation|exc1-chain|s16r0|om', {}).get('norm'),
             'measure': steps.get('measure|chain|s16r0', {}).get('norm'),
             'source_estimation': steps.get('source_estimation|chain|s16r0-sconvA|ws', {}).get('norm'),
             'cell_uniform_reconstruction_loss': corners.get('chain|sconvA|ws', {}).get('bin')}
    shares = {k: (v ** 2 / tot if v is not None and tot > 0 else None) for k, v in parts.items()}
    seq = sum(shares[k] for k in ('realisation', 'measure', 'source_estimation') if shares[k] is not None)
    # H_EXC CONDITIONAL share: the squared-error reduction between the factorial corners EXC(s16, Omega_frame) and chain(s_conv, W_s)
    # (execution / realisation, source estimation and measure all changed: the telescoping end point of the three steps)
    cu = corners.get('chain|sconvA|ws')
    share = float(1.0 - (cu['bin'] / e['bin']) ** 2) if (e and cu and e['bin'] > 0) else None
    return {'corners': corners, 'exc_reproduces_wl119a': rep, 'steps': steps, 'parts': parts, 'squared_shares_of_EXC_error': shares,
            'execution_measure_estimation_share': share,
            'execution_measure_estimation_share_rule': '1 - (bin[chain|sconvA|ws] / bin[exc1|s16r0|om])^2 (pooled bin errors; telescoping end point)',
            'sequential_step_squared_share_sum_descriptive': seq}


def collisions(root, obj):
    """C.4 in-room verification of the listed collision candidates of one object (VERIFY_RULE) and the per-eps-level states
    (LEVEL_STATES_RULE). The candidate lists are re-derived from the stored LP results with infofloor_b.collide_levels (the rule that
    wrote top_<eps>; levels[<eps>].top_matches_file records the agreement); a collide file of another format is refused, and so is a
    colv file whose lights or weights differ from the listed result's side (infofloor_b.colv_mismatch: a stale in-room measurement of
    an earlier collide file). A measurement with fewer than 2 replicas or a non-finite se_rel is listed in
    levels[<eps>].unusable_measurements and not counted as measured."""
    res = jload(root / 'C' / f'collide_{obj}.json')
    if res is None:
        return None
    if (res.get('format') != IF.COLLIDE_FORMAT or not isinstance(res.get('eps_levels'), dict)
            or not isinstance(res.get('eps_lp_levels'), dict)):
        raise ValueError(f"C/collide_{obj}.json has format {res.get('format')!r}, not {IF.COLLIDE_FORMAT!r}: it was written by superseded code "
                         f"(the removed stageC_b collide job, or infofloor_b before the C-01 / C-02 candidate rule); delete it and the "
                         f"colv_{obj}_* files, and re-run 'infofloor_b.py ROOT {obj} collide' and the Cver stage")
    dz = np.load(root / 'C' / f'dict_{obj}.npz')
    s16 = dz['s16'].astype(np.float64); S = 0.5 * (dz['sA'] + dz['sB']).astype(np.float64)
    act = np.nonzero(S.max(0) > 0)[0]
    om = np.tile(dz['om'].astype(np.float64), dz['FA'].shape[1] // NB)
    cr = RULES['collision']
    # the LP's absolute slack (infofloor_b: eps_abs = 1e-4 x the mean of the dictionary S over the active input cells), granted here
    ea = float(res['eps_abs']) if res.get('eps_abs') is not None else cr['eps_abs_frac'] * float(S[:, act].mean())
    lev = IF.collide_levels(res, obj)
    R = res['results']
    out = {'eps_levels': res['eps_levels'], 'eps_lp_levels': res['eps_lp_levels'], 'eps_abs': ea, 'eps16_source': res.get('eps16_source'),
           'se_kind': 'replica-paired differences of the two sides (shared per-light seeds act as common random numbers)',
           'candidate_rule': IF.CANDIDATE_RULE, 'support_rule': IF.SUPPORT_RULE, 'verification_rule': VERIFY_RULE,
           'level_states_rule': LEVEL_STATES_RULE, 'verified': [], 'levels': {}}
    for en in res['eps_levels']:
        L = lev[en]
        eps = float(res['eps_levels'][en]); eps_lp = float(res['eps_lp_levels'][en])   # verification at the full eps (LP solved at eps / 2)
        file_top = [R.index(r) for r in res.get(f'top_{en}', []) if r in R]
        n_found = n_ver = n_reach = 0
        unusable = []
        for rank, idx in enumerate(L['top_result_idx']):
            r = R[idx]
            fa, fb = root / 'C' / f'colv_{obj}_{idx}_a.npz', root / 'C' / f'colv_{obj}_{idx}_b.npz'
            if not (fa.exists() and fb.exists()):
                continue
            side = {}
            for nm, fn in (('a', fa), ('b', fb)):
                z = np.load(fn)
                bad = IF.colv_mismatch(z['ids'] if 'ids' in z.files else None, z['w'] if 'w' in z.files else None, r[nm])
                if bad:
                    raise ValueError(f'C/{fn.name} does not belong to collide result {idx} side {nm}: {bad}; a stale in-room measurement '
                                     f'(of an earlier collide file): delete C/colv_{obj}_* and re-run the Cver stage')
                w = z['w'].astype(np.float64)
                side[nm] = {'s': np.einsum('j,jrcb->rcb', w, z['s'].astype(np.float64)), 'F1': np.einsum('j,jrcb->rcb', w, z['F1'].astype(np.float64))}
            # replica r of side a and of side b use the same per-light seeds (stageC_b.job_colverify): pair them
            nrep = min(side['a']['s'].shape[0], side['b']['s'].shape[0])
            if nrep < 2:                                                           # no replica-paired SE: not a usable measurement
                unusable.append({'result_idx': idx, 'rank': rank, 'nrep': int(nrep), 'reason': 'fewer than 2 replicas'})
                continue
            sa, sb = side['a']['s'][:nrep].reshape(nrep, -1), side['b']['s'][:nrep].reshape(nrep, -1)
            Fa, Fb = side['a']['F1'][:nrep].reshape(nrep, -1), side['b']['F1'][:nrep].reshape(nrep, -1)
            ds = sa.mean(0) - sb.mean(0); se_s = (sa - sb).std(0, ddof=1) / math.sqrt(nrep)
            lvl = 0.5 * (sa.mean(0) + sb.mean(0))
            cell_ok = np.abs(ds) <= eps * lvl + ea + cr['s_sig'] * se_s          # (i) the encoding test
            g = np.zeros(Fa.shape[1])
            if r['kind'] == 'patch':
                g[r['index'] * NB:(r['index'] + 1) * NB] = om[r['index'] * NB:(r['index'] + 1) * NB]
                fmin = cr['patch_exitance_min']
            else:
                g[r['index']] = 1.0; fmin = cr['functional_min']
            ga, gb = Fa @ g, Fb @ g
            gm = max(0.5 * (ga.mean() + gb.mean()), 1e-300)
            rel = (ga.mean() - gb.mean()) / gm
            se_rel = float((ga - gb).std(ddof=1)) / math.sqrt(nrep) / gm
            if not (math.isfinite(se_rel) and math.isfinite(rel) and np.isfinite(ds[act]).all() and np.isfinite(se_s[act]).all()):
                unusable.append({'result_idx': idx, 'rank': rank, 'nrep': int(nrep),
                                 'reason': 'non-finite rel / se_rel, or non-finite delta s / se_s on an active input cell'})
                continue
            n_found += 1
            # does the deployable s16 recipe separate the pair? (dictionary s16 of the two mixtures)
            ia = np.array([int(k) for k in r['a']]); wa = np.array([r['a'][k] for k in r['a']])
            ib = np.array([int(k) for k in r['b']]); wb = np.array([r['b'][k] for k in r['b']])
            s16a, s16b = wa @ s16[ia], wb @ s16[ib]
            sep16 = float(np.abs(s16a - s16b)[act].sum() / max(0.5 * (s16a + s16b)[act].sum(), 1e-300))
            thr = eps + fmin                                                       # (ii) propagation bound + materiality
            margin = abs(rel) - cr['sig'] * se_rel - thr
            cell_all = bool(cell_ok[act].all()); func_ok = bool(margin >= 0)
            ver = bool(cell_all and func_ok)
            lpf = IF.lp_fields(r['functional_rel_diff'], r['kind'], eps, eps_lp)
            reach = lpf['lp_reaches_verification_threshold']                       # |rel_LP| >= eps + fmin (else in the band)
            out['verified'].append({'eps': en, 'eps_value': eps, 'eps_lp': eps_lp, 'nrep': int(nrep), 'rank': rank,
                                    'kind': r['kind'], 'index': r['index'], 'result_idx': idx, 'lp_functional_rel_diff': r['functional_rel_diff'],
                                    'lp_bound': eps_lp, 'lp_margin': lpf['lp_margin'], 'lp_margin_norm': lpf['lp_margin_norm'], 'fmin': fmin,
                                    'lp_verification_threshold': lpf['lp_verification_threshold'], 'lp_reaches_verification_threshold': reach,
                                    'measured_functional_rel_diff': float(rel), 'se': float(se_rel), 'propagation_bound': eps,
                                    'threshold': float(thr), 'margin': float(margin), 'margin_norm': float(margin / fmin),
                                    's_cells_within': float(cell_ok[act].mean()), 'cell_test_ok': cell_all, 'functional_test_ok': func_ok,
                                    's_rel_l1_measured': float(np.abs(ds)[act].sum() / max(lvl[act].sum(), 1e-300)), 's16_separation_rel_l1': sep16,
                                    'g_level_quantile': r.get('g_level_quantile'), 'verified': ver})
            n_ver += int(ver); n_reach += int(reach)
        # LEVEL_STATES_RULE, in this order
        if L['n_LP_ok'] == 0:
            state = STATE_NO_LP
        elif L['n_candidates'] == 0:
            state = STATE_NONE
        elif n_ver:
            state = STATE_VERIFIED
        elif n_found == L['n_measured']:
            state = STATE_MEASURED if n_reach else STATE_BAND
        else:
            state = STATE_NOT_MEASURED
        out['levels'][en] = dict(L, top_matches_file=bool(file_top == L['top_result_idx']), n_measured_found=n_found, n_verified=n_ver,
                                 n_measured_reaching_verification_threshold=n_reach, n_measured_in_band=n_found - n_reach,
                                 n_measurement_unusable=len(unusable), unusable_measurements=unusable, state=state)
    out['states'] = {en: out['levels'][en]['state'] for en in res['eps_levels']}
    out['any_verified'] = {en: bool(any(v['verified'] for v in out['verified'] if v['eps'] == en)) for en in res['eps_levels']}
    out['not_supported_collision_clause'] = bool(all(out['states'].get(en) in NOT_SUPPORTED_STATES for en in IF.COLLIDE_EPS_LEVELS))
    return out


def h_src_decision(q_coarse, fl, col, tol):
    """H_SRC (H_SRC_RULE) from the C.1 (coarse) qualification, the C.3 floor (fl: floor_at_1536 unconstrained) and the sphere's
    collision result col (collisions(); None if collide_sph.json is missing: every level then counts as NOT_RUN and the collision
    clause of NOT_SUPPORTED is open). Returns (label, why, inputs)."""
    levels = IF.COLLIDE_EPS_LEVELS
    states = {en: ((col or {}).get('states') or {}).get(en, 'NOT_RUN') for en in levels}
    lv = (col or {}).get('levels') or {}
    av = (col or {}).get('any_verified') or {}
    ver16 = bool(av.get('s16_precision')); ver_any = bool(any(av.values()))
    ver_levels = [en for en in levels if av.get(en)]
    clause = bool(col is not None and all(states[en] in NOT_SUPPORTED_STATES for en in levels))
    eps_l = (col or {}).get('eps_levels') or {}
    e16 = eps_l.get('s16_precision')
    le16 = (bool(all(float(v) <= float(e16) + 1e-12 for v in eps_l.values())) if e16 is not None and eps_l else None)
    ci = (fl or {}).get('bin_ci95')
    per = lambda k: {en: (lv.get(en) or {}).get(k) for en in levels}
    inputs = {'C1_qualified_coarse': bool(q_coarse), 'tol': tol, 'floor_bin': (fl or {}).get('bin'), 'floor_bin_ci95': ci,
              'collide_file_present': col is not None, 'collision_states': states, 'cap_truncated': per('cap_truncated'),
              'n_LP_ok': per('n_LP_ok'), 'n_candidates': per('n_candidates'), 'n_measured': per('n_measured'),
              'n_measured_found': per('n_measured_found'), 'n_verified': per('n_verified'),
              'dense_material_dropped': {en: {k: ((lv.get(en) or {}).get('dense_material_dropped') or {}).get(k) for k in ('n', 'max_dense_rel')}
                                         for en in levels},
              'verified_collision_s16': ver16, 'verified_collision_any': ver_any, 'verified_levels': ver_levels,
              'eps_levels_le_eps16': le16, 'not_supported_collision_clause': clause, 'rule': H_SRC_RULE}
    if not q_coarse:
        return 'NOT_EVALUABLE', 'C.1 (coarse) not qualified', inputs
    if not ci:
        return 'NOT_EVALUABLE', 'the C.3 floor (ridge_sph.json floor_at_1536) is missing', inputs
    st_txt = ', '.join(f'{en}: {states[en]} (n_LP_ok {(lv.get(en) or {}).get("n_LP_ok")})' for en in levels)
    trunc = [en for en in levels if (lv.get(en) or {}).get('cap_truncated')]
    tr_txt = (('; cap-truncated levels (only the top candidates by margin are listed; listed measured / listed): ' + ', '.join(
        f'{en} {(lv.get(en) or {}).get("n_measured_found")} / {(lv.get(en) or {}).get("n_measured")}' for en in trunc)) if trunc else '')
    if ver_any and ci[0] > tol:
        return 'SUPPORTED', (f'a collision verifies at {", ".join(ver_levels)} and the C.3 floor lower 95 % bound {ci[0]:.4f} > {tol}'
                             f'{tr_txt}'), inputs
    if ci[1] <= tol and clause:
        return 'NOT_SUPPORTED', (f'C.3 floor upper 95 % bound {ci[1]:.4f} <= {tol} and no collision verified at any eps level ({st_txt})'
                                 f'{tr_txt}'), inputs
    why = []
    if ci[0] > tol and not ver_any:
        why.append(f'the C.3 floor lower 95 % bound {ci[0]:.4f} > {tol} but no collision verifies at any eps level')
    elif ci[0] <= tol < ci[1]:
        why.append(f'the C.3 floor 95 % CI [{ci[0]:.4f}, {ci[1]:.4f}] contains {tol}')
    elif ci[1] <= tol and not clause:
        if col is None:
            why.append(f'the C.3 floor upper 95 % bound {ci[1]:.4f} <= {tol} but the collision test did not run (collide_sph.json missing)')
        else:
            why.append(f'the C.3 floor upper 95 % bound {ci[1]:.4f} <= {tol} but the collision clause is open at '
                       + ', '.join(f'{en} (n_LP_ok {(lv.get(en) or {}).get("n_LP_ok")})' for en in levels
                                   if states[en] not in NOT_SUPPORTED_STATES))
    return 'INCONCLUSIVE', '; '.join(why) + f' ({st_txt}){tr_txt}', inputs


def translation(root, obj):
    """Chain-set operators at the moved pose vs the original pose (common random numbers): relative Frobenius difference."""
    a = root / 'C' / f'op_{obj}_coarse_in_coarse_m1.npz'; b = root / 'C' / f'op_{obj}_moved_coarse_in_coarse_m1.npz'
    if not (a.exists() and b.exists()):
        return None
    za, zb = np.load(a), np.load(b)
    shp = tuple(int(x) for x in za['shape'])
    A = np.zeros(shp); B = np.zeros(shp)
    np.add.at(A, (za['rows'], za['cols']), za['vals']); np.add.at(B, (zb['rows'], zb['cols']), zb['vals'])
    d = float(np.linalg.norm(A - B) / max(np.linalg.norm(A), 1e-300))
    return {'rel_frobenius': d, 'ok': bool(d <= RULES['translation_rel_max'])}


def rigid_edit(root):
    """EXC and the chain-set operator X applied to the WL119A sources of S and S_moved vs the WL119A C1 tables' F1 (r0 / r1)."""
    wl = root / 'wl119a' / 'C'
    T = np.load(wl / 'exc.npz')['T'].astype(np.float64)
    zo = np.load(root / 'C' / 'op_sph_coarse_in_coarse_m1.npz')
    shp = tuple(int(x) for x in zo['shape']); X = np.zeros(shp); np.add.at(X, (zo['rows'], zo['cols']), zo['vals'])
    ws = zo['w_s'].astype(np.float64); om = zo['om_frame'].astype(np.float64)
    out = {}
    for fix in ('S', 'S_moved'):
        st = np.load(wl / f'state_{fix}.npz'); nr = int(st['nrect'])
        s = st['s'][nr:, :, 0].astype(np.float64).reshape(-1)
        F = [np.load(wl / f'tab_{fix}_sub1_r{r}.npz')['F1'][nr:, :, 0].astype(np.float64).reshape(-1) for r in (0, 1)]
        row = {}
        for nm, P in (('EXC_om', T @ (s / om)), ('X_ws', X @ (s / np.maximum(ws, 1e-300)))):
            num = (P - F[0]) @ (P - F[1]); den = F[0] @ F[1]
            row[nm] = {'bin_debiased': math.sqrt(max(num, 0) / den), 'flux': float((P * om).sum() / max(0.5 * ((F[0] + F[1]) * om).sum(), 1e-300))}
        out[fix] = row
    return out


def linearity(root):
    out = {}
    rng = np.random.default_rng(3)
    for fn in sorted((root / 'C').glob('op_*_in_*.npz')):
        z = np.load(fn)
        vals = z['vals'].astype(np.float64)
        out[fn.stem] = {'min_entry': float(vals.min()) if len(vals) else 0.0, 'negative_mass': float(-vals[vals < 0].sum()), 'nnz': int(len(vals))}
    T = np.load(root / 'wl119a' / 'C' / 'exc.npz')['T'].astype(np.float64)
    a = rng.random(T.shape[1]); b = rng.random(T.shape[1])
    out['EXC'] = {'min_entry': float(T.min()), 'negative_mass': float(-T[T < 0].sum()), 'zero': float(np.abs(T @ np.zeros(T.shape[1])).max()),
                  'superposition_rel': float(np.abs(T @ (a + b) - T @ a - T @ b).max() / max(np.abs(T @ (a + b)).max(), 1e-300))}
    lp = root / 'C' / 'linpair_sph.npz'
    if lp.exists():
        z = np.load(lp)
        A, B, AB = (z[k].astype(np.float64).reshape(z[k].shape[0], -1) for k in ('A', 'B', 'AB'))
        d = AB.mean(0) - A.mean(0) - B.mean(0)
        nrep = A.shape[0]
        var = (AB.var(0, ddof=1) + A.var(0, ddof=1) + B.var(0, ddof=1)) / nrep
        lvl = AB.mean(0)
        ssq = float((d ** 2).sum() - var.sum()) / max(float((lvl ** 2).sum()), 1e-300)      # debiased signed squared difference
        # SE of the debiased signed squared difference by the replica bootstrap
        bs = []
        for _ in range(200):
            j = rng.integers(0, nrep, nrep)
            dd = AB[j].mean(0) - A[j].mean(0) - B[j].mean(0)
            vv = (AB[j].var(0, ddof=1) + A[j].var(0, ddof=1) + B[j].var(0, ddof=1)) / nrep
            bs.append(float((dd ** 2).sum() - vv.sum()) / max(float((AB[j].mean(0) ** 2).sum()), 1e-300))
        se = float(np.std(bs))
        out['physical_superposition'] = {'pair': z['pair'].tolist(), 'signed_sq_rel': ssq, 'se': se,
                                         'ok': bool(abs(ssq) <= RULES['superposition_sig'] * se + 1e-12),
                                         'sum_rel_diff': float(d.sum() / max(lvl.sum(), 1e-300))}
    return out


R2O_NOTE = ('glass first-event gather floor: the binned oracle F1 gathered on the 8 ECRO state rays per room row vs the exact glass '
            'radiance on the same rays; it includes the cell x bin binning AND the 8-ray quadrature error of the peaked exact field (the '
            'two sides integrate different integrands on the shared rays, so the quadrature does not cancel): not a pure binning floor')


def r2o_floor(root):
    """Glass first-event gather floor (descriptive; stageC keys R2o_gather_floor and its alias R2o_binning_floor, the earlier name):
    the exact glass-sender incident radiance at room cells (E/r2o, per light, two replicas; integrated along the same ECRO state rays
    and weights) vs the ECRO state-ray gather of the binned oracle F1 (glass Bq = F1_exact, room Bq = 0; per-light masked rays):
    debiased relative error per light (room rows). Both sides use the same 8 state rays per row but integrate different integrands: the
    binned F1 is smooth within a cell x bin, while the exact glass radiance along a ray is peaked (a ray either sees the light's image
    through the glass or not), so the exact side's per-row quadrature error does not cancel. The value is the first-event gather floor
    (binning + the 8-ray quadrature of the peaked exact field), not a pure binning floor."""
    st = np.load(root / 'E' / 'state_diel_coarse.npz')
    hit = st['hit'].astype(np.int64); dbin = st['dbin'].astype(np.int64); cz = st['cz'].astype(np.float64)
    nr = int(st['nrect']); N = hit.shape[0]
    zf = np.load(root / 'C' / 'f1exact_sph_L1.npz'); F1 = zf['F1'].astype(np.float64)             # [160, ng, NB]
    rA, rB = [np.load(root / 'E' / f'r2o_coarse_r{r}.npz')['r2o'].astype(np.float64) for r in (0, 1)]   # [160, N, NB]
    ray = np.arange(N * C.K); pid = ray // C.K
    sel = (pid < nr) & (hit.ravel() >= nr)
    rows = (pid[sel]) * NB + (ray[sel] % C.K) // C.KAPPA
    cols = (hit.ravel()[sel] - nr) * NB + dbin.ravel()[sel]
    rw = cz.ravel()[sel] * (2 * math.pi / NB) / C.KAPPA
    blk = {}
    for li, ri in zip(st['blk_light'], st['blk_ray']):
        blk.setdefault(int(li), set()).add(int(ri))
    rid = ray[sel]
    nums, dens = [], []
    for li in range(F1.shape[0]):
        m = np.ones(len(rows), bool)
        if li in blk:
            m &= ~np.isin(rid, np.fromiter(blk[li], np.int64))
        g = np.bincount(rows[m], weights=rw[m] * F1[li].reshape(-1)[cols[m]], minlength=N * NB)[:nr * NB]
        a = rA[li, :nr].reshape(-1); b = rB[li, :nr].reshape(-1)
        nums.append(float((g - a) @ (g - b))); dens.append(float(a @ b))
    nums, dens = np.array(nums), np.array(dens)
    import stats_b as SB
    return {'room_rows_bin': SB.boot_lights(nums, dens), 'heldout': SB.boot_lights(nums[128:], dens[128:]), 'note': R2O_NOTE}


def _cell_uniform_alias(sel):
    """An S2 selection (srcan_b S2_selection) with cell_uniform_sufficient_encoding, the accurate name of information_sufficient_encoding
    (the old key is kept as an alias with the same value); None stays None."""
    if not sel:
        return sel
    sel = dict(sel)
    sel.setdefault('cell_uniform_sufficient_encoding', sel.get('information_sufficient_encoding'))
    sel.setdefault('information_sufficient_encoding', sel['cell_uniform_sufficient_encoding'])
    return sel


def main(root):
    root = Path(root)
    out = {'rules': RULES}
    out['C1'] = c1(root)
    q_coarse = bool(out['C1'].get('coarse') and out['C1']['coarse']['qualified'])
    z1 = jload(root / 'C' / 'srcan_sph_L1.json')
    out['C2_factorial'] = factorial(z1) if z1 else None
    rg = jload(root / 'C' / 'ridge_sph.json')
    out['C3_floor'] = ({'learning_curve': {n: c['heldout_dictionary'] for n, c in rg['learning_curve'].items()},
                        'floor_at_1536': rg['floor_at_1536'], 'c2_lights_at_1536': rg['learning_curve']['1536']['c2_lights'],
                        'family_transfer_E1_fields': rg.get('family_transfer_E1_fields'), 'S_singular_values': rg['S_singular_values']} if rg else None)
    out['C3_floor_lens'] = jload(root / 'C' / 'ridge_lens.json')
    out['C4_collisions'] = {o: collisions(root, o) for o in ('sph', 'lens')}
    out['C5_ladder'] = {'sph': z1['C5_ladder'] if z1 else None, 'selection': _cell_uniform_alias(z1['S2_selection']) if z1 else None}
    zl = jload(root / 'C' / 'srcan_lens_L1.json')
    out['C5_ladder']['lens'] = zl['C5_ladder'] if zl else None
    out['C5_ladder']['lens_selection'] = _cell_uniform_alias(zl.get('S2_selection')) if zl else None
    out['C6_locality'] = ({'floor': rg['locality_floor'], 'necessity': rg['locality_necessity'],
                           'nonlocal_exit_share_median': z1['C6_nonlocal_exit_share_median']} if rg and z1 else None)
    out['C7_f2'] = jload(root / 'C' / 'f2_sph.json')
    out['C8_rough'] = jload(root / 'C' / 'rough.json')
    out['C9_translation'] = {'sph': translation(root, 'sph'), 'lens': translation(root, 'lens')}
    try:
        out['C9_rigid_edit'] = rigid_edit(root)
    except FileNotFoundError as e:
        out['C9_rigid_edit'] = {'error': repr(e)}
    out['C10_linearity'] = linearity(root)
    try:
        out['R2o_gather_floor'] = r2o_floor(root)
    except FileNotFoundError as e:
        out['R2o_gather_floor'] = {'error': repr(e)}
    out['R2o_binning_floor'] = out['R2o_gather_floor']              # alias (earlier key name of the same floor)
    # ---- frozen decisions
    tol = RULES['tol_info']
    fl = out['C3_floor']['floor_at_1536']['unconstrained'] if out['C3_floor'] else None
    col = out['C4_collisions']['sph']
    h_src, h_src_why, h_src_in = h_src_decision(q_coarse, fl, col, tol)
    ver16, ver_any = h_src_in['verified_collision_s16'], h_src_in['verified_collision_any']
    fac = out['C2_factorial']
    rep = fac['exc_reproduces_wl119a'] if fac else None
    exc_rep_ok = bool(rep and rep['ok'])
    exc_rep_why = None if exc_rep_ok else ('the EXC(s16, Omega_frame) corner is missing from the factorial' if rep is None else
                                           'the EXC(s16, Omega_frame) corner does not reproduce the WL119A per-light medians '
                                           '(0.523 / 0.206 / 1.075) within the tolerances (C.2 reproduction check)')
    cu = fac['corners'].get('chain|sconvA|ws') if fac else None
    share = fac['execution_measure_estimation_share'] if fac else None
    h_exc_why = None
    if not q_coarse or fl is None or cu is None:
        h_exc = 'NOT_EVALUABLE'
        h_exc_why = 'C.1 not qualified, or the C.3 floor or the cell-uniform corner (chain|sconvA|ws) missing'
    elif not exc_rep_ok:
        h_exc = 'NOT_EVALUABLE'; h_exc_why = exc_rep_why
    elif fl['bin_ci95'][1] <= tol and cu['bin_ci95'][0] > tol:
        h_exc = 'SUPPORTED'
    elif share is not None and share >= RULES['exc_partial_share']:
        h_exc = 'CONDITIONAL'
    elif fl['bin_ci95'][0] > tol or cu['bin_ci95'][1] <= tol:
        h_exc = 'NOT_SUPPORTED'
    else:
        h_exc = 'INCONCLUSIVE'
    st = fac['steps'] if fac else {}
    me = max([v['norm'] for k, v in st.items() if k.startswith(('measure|chain|s16r0', 'realisation|exc1-chain|s16r0'))] or [0.0])
    sel = out['C5_ladder']['selection'] or {}
    # S2 encodings come from the C ladder: not evaluable without C.1 (stop table); fine1a also needs the set-2 confirmation
    s2_dep = sel.get('deployable_sufficient_encoding') if q_coarse else None
    s2_cu = sel.get('cell_uniform_sufficient_encoding') if q_coarse else None
    conf2 = sel.get('confirmed_on_set2') is True
    x1a = bool(q_coarse and exc_rep_ok and me >= RULES['trigger_main_effect'])
    fine1a = bool(q_coarse and s2_dep is not None and conf2)
    trig_why = {}
    if q_coarse and not exc_rep_ok:
        trig_why['x1a'] = 'blocked: ' + exc_rep_why
    if q_coarse and s2_dep is not None and not conf2:
        trig_why['fine1a'] = f'blocked: the deployable encoding {s2_dep} is not confirmed on the confirmation chain-set halves (confirmed_on_set2)'
    if not q_coarse:
        trig_why['all'] = 'C.1 (coarse) not qualified: S2 encodings and every Stage E trigger blocked'
    out['decisions'] = {'C1_qualified_coarse': q_coarse, 'C1_qualified_spr': bool(out['C1'].get('spr') and out['C1']['spr']['qualified']),
                        'H_SRC': h_src, 'H_SRC_why': h_src_why, 'H_SRC_inputs': h_src_in,
                        'H_EXC': h_exc, 'H_EXC_why': h_exc_why, 'exc_reproduces_wl119a': exc_rep_ok,
                        'verified_collision_s16': ver16, 'verified_collision_any': ver_any,
                        'locality_necessity': bool(out['C6_locality'] and out['C6_locality']['necessity']),
                        'S2_encoding': s2_dep, 'S2_cell_uniform_encoding': s2_cu, 'S2_information_encoding': s2_cu,
                        'S2_confirmed_on_set2': (conf2 if s2_dep is not None else None),
                        'E_triggers': {'x1a': x1a, 'fine1a': fine1a, 'oracle_arms': q_coarse, 'measure_or_realisation_main_effect': me,
                                       'why': trig_why}}
    out['summary'] = {k: out['decisions'][k] for k in ('C1_qualified_coarse', 'H_SRC', 'H_EXC', 'S2_encoding', 'locality_necessity')}
    out['summary']['H_SRC_collision_states'] = h_src_in['collision_states']
    tmp = root / 'C' / 'stageC.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, root / 'C' / 'stageC.json')
    print(json.dumps(out['summary']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
