"""WL119B (D01B) Stage D analysis: output representation attribution (CPU).
  python analyzeD_b.py ROOT select      -> ROOT/D/stageD.json (v_pt contract, table semantics, contrasts, candidate verdicts, selection,
                                           conditional views, null readout, held-out replication of the table attribution, H_OUT_why)
  python analyzeD_b.py ROOT validate    -> ROOT/D/stageD.json updated (validation of the selected candidate; next candidate once; the
                                           held-out replication recomputed)
Frozen rules: protocol/d01b.json stage_D (RULES_D below is embedded there as rules_code).
  * Metric: WL119A debiased block metric (two camera seeds as the independent replicas) of a contrast e, normalised by the class-2 probe
    at the exact read (v_pt) of the ROI. A contrast e = a - b - c + d is evaluated as X = e + v_pt (X = a - b - c + 2 d for the
    interaction e_I = v_SA - v_S - v_A + v_pt) against H = v_pt, per seed with common random numbers (one probe K group per view).
  * SE of every contrast, candidate verdict, the selection margin, the v_pt contract, the table-semantics check, the null readout, the
    validation and the held-out replication: delete-one-launch jackknife over the per-32-spp-launch 8 x 8-block sums of both seeds (the
    stats_b.debiased_launch form on the blocks entirely inside the ROI, i.e. 64 ROI pixels; independent parts such as the validation
    lights are separate jackknife groups). Where actual tables are read, the table-replica variance is added: the first-order change of
    the statistic along the realisation (r0 - r1) / sqrt 2 of the replica readout difference on the same launches (the noise of one
    replica), per read replica. The masked-pixel block bootstrap (WL119A C1 form) is reported as 'se_bootstrap' (its value as
    'eps_masked'); it is the primary SE only with fewer than 20 full blocks or fewer than 2 launches on a seed (se_kind says so).
    SE components of every row: se_camera (the launch jackknife: camera and probe Monte Carlo noise) and se_table (the table-replica
    variance; None where no actual table is read); both None under the bootstrap fallback. n_eff = (sum w b d)^2 / sum (w b d)^2 from
    the blocks used.
  * Three-state verdicts at tol 0.05: ADEQUATE iff eps <= 0.05 and SE <= 0.015 (WL119A analyzeC_d01.verdict); INADEQUATE iff
    eps - 2 SE > 0.05; otherwise PRECISION_LIMITED; a missing value -> NOT_EVALUABLE. Support gate (stats_b.support_gate; pre-freeze
    decision D1): n_eff < 20 -> NOT_EVALUABLE only when the SE is the masked-pixel block bootstrap (its validity rests on block
    independence); a launch-jackknife SE (>= 2 launches per seed, >= 20 full blocks) does not depend on n_eff, which is then reported
    descriptively (n_eff_gate_applied False).
  * v_pt contract (S_V0 receiver minus caustic, S_VCS floor caustic, S_VCC ceiling, LZ_V0 receiver; 4 ROIs x 2 tests, Bonferroni z 2.73
    for 5 % familywise): per ROI |signed_sq| <= max(2.73 SE, 0.01^2) and |energy ratio - 1| <= 0.005 + 2.73 SE; every test must pass.
    A contract ROI that is missing (view not run, ROI absent or < 64 px, no v_pt) is recorded in contract_missing; a missing sphere
    contract ROI makes the v_pt contract (and contract_ok) False, a missing LZ_V0 receiver is recorded only.
  * Table semantics (sphere views S_V0 / S_VCS / S_VCC, on the view's gated ROI): v_SA[coarse, 1] vs the WL119A coarse table and
    v_SA[spr, 1] vs the WL119A SPR table read on the same paths (class-2 reads; table replica k on seed k): |signed_sq| <=
    max(2.73 SE, 0.01^2). A failure on a sphere view makes contract_ok False (Stage D NOT EVALUABLE). Probe exhaustion rates reported.
    contract_fail_reason names every failing component (v_pt contract ROI and test, missing sphere contract ROI, table-semantics view
    and level); None when contract_ok.
  * Candidate order: (state size, max gated eps (inf if not evaluable), -level); selection: the first candidate ADEQUATE on every gated
    sphere ROI with eps + 1 SE <= 0.05; a validation failure -> the next adequate candidate in this order, once. When the validation
    attempts end without an ADEQUATE candidate, selection.candidate is None and selection.last_validated names the last validated
    candidate (selection.tried lists every attempt).
  * H_OUT (frozen): SUPPORTED iff every candidate is INADEQUATE on >= 1 gated ROI; NOT SUPPORTED iff a validated candidate is ADEQUATE;
    INCONCLUSIVE otherwise; NOT_EVALUABLE iff contract_ok is False. H_OUT_why records (rule unchanged) which candidates are INADEQUATE
    where, which gated ROIs are NOT_EVALUABLE / PRECISION_LIMITED and for which candidates, the selection blockers per candidate and
    the validation verdicts.
  * Null readout (M@V0): complete transport vs the WL119A path reference with half h0 on the seed-0 side and h1 on the seed-1 side.
  * Held-out replication of the table attribution (descriptive, selection-independent; synthesis #8(g)): on held-out C2 lights 128 and
    129, views V0 (receiver minus caustic) and ZC (floor caustic), the WL119A coarse and SPR C2 tables read on the same paths
    (stageD_b hoattr) vs the camera's class-2 HIGH, per light and pooled over the two lights, with the metric, SE and three-state labels
    of the validation (readout_parts) and the coarse - SPR difference with the paired launch jackknife (metric_diff / jk_diff)."""
import json, math, os, sys, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import stats_b as SB  # noqa: E402

TOL = 0.05
SE_MAX = 0.015                  # Stage D precision condition of ADEQUATE (WL119A analyzeC_d01.verdict)
CLASS2_SHARE_MIN = 0.01
Z_FW = 2.73                     # Bonferroni z for 8 tests (4 contract ROIs x 2) at 5 % familywise
SSQ_FLOOR = 0.01 ** 2           # materiality floor of a signed_sq test
MIN_FULL = SB.MIN_FULL_BLOCKS   # 20: fewer full blocks -> the masked-pixel block bootstrap is the primary SE (and the n_eff gate applies)
CONTRACT = {'energy_abs': 0.005, 'sig': Z_FW, 'signed_sq_floor': SSQ_FLOOR}
B2 = 2 + 6 * 6 + 3 + 1          # tracer_b.B_ADDR + R1 * 3 + (class 2 - 1): the camera's R1 class-2 HIGH
SQ2 = math.sqrt(2.0)
CANDS = [('coarse', 1, 1), ('spr', 4, 1), ('coarse', 1, 4), ('spr', 4, 4)]
CANDS_COND = [('f8', 8, 1), ('f8', 8, 4), ('coarse', 1, 16), ('spr', 4, 16)]
# gated sphere ROIs: (view, ROI); the receiver minus the caustic at V0, the caustic at the caustic zoom, the ceiling at the ceiling zoom
SPH_GATED = [('S_V0', 'receiver_minus_caustic'), ('S_VCS', 'floor_caustic'), ('S_VCC', 'ceiling')]
COND_VIEW = {'S_V0': 'S_V0_cond', 'S_VCS': 'S_VCS_cond', 'S_VCC': 'S_VCC_cond'}
BASE_VIEW = {c: b for b, c in COND_VIEW.items()}
LENS_GATED = [('LZ_V0', 'receiver'), ('LZ_VCL', 'focal'), ('LZ_VTL', 'through_focal')]
CONTRACT_ROIS = SPH_GATED + [('LZ_V0', 'receiver')]       # v_pt contract ROIs (a missing sphere one -> contract_ok False)
# table semantics: (level, probe v_SA[level, 1], WL119A table file of replica k)
TS_CHECKS = (('coarse', 'SA_coarse_m1', 'tab_S_sub1_r{}.npz'), ('spr', 'SA_spr_m1', 'tab_S_spr_sub1_r{}.npz'))
# validation (selected candidate) and held-out replication (WL119A coarse / SPR tables): views and their ROIs
VAL_LIGHTS = (128, 129, 130, 131)
VAL_VIEWS = (('V0', 'receiver_minus_caustic'), ('ZC', 'floor_caustic'))
HO_LIGHTS = (128, 129)
HO_VIEWS = VAL_VIEWS
HO_TABLES = ('coarse', 'spr')   # stageD_b.HO_TABLES: '<name>_r0', '<name>_r1'
RULES_D = {'tol': TOL, 'class2_share_min': CLASS2_SHARE_MIN, 'contract': CONTRACT, 'margin': 'eps + 1 SE <= tol',
           'se': 'delete-one-launch jackknife on the blocks entirely inside the ROI (+ table-replica variance where actual tables are read); '
                 'masked-pixel block bootstrap secondary (se_bootstrap), primary below min_full_blocks full blocks or with < 2 launches on '
                 'a seed; components se_camera (launch jackknife: camera and probe Monte Carlo noise) and se_table (table replicas; None '
                 'without actual tables), both None under the bootstrap',
           'se_max_adequate': SE_MAX, 'min_full_blocks': MIN_FULL, 'bonferroni_z': Z_FW, 'signed_sq_floor': SSQ_FLOOR,
           'n_eff_min': SB.N_EFF_MIN,
           'three_state': 'ADEQUATE iff eps <= tol and SE <= se_max_adequate; INADEQUATE iff eps - 2 SE > tol; NOT_EVALUABLE iff eps is '
                          'missing or the support gate fails; else PRECISION_LIMITED',
           'support_gate': 'n_eff >= n_eff_min applies to block-bootstrap SEs only (their validity rests on block independence); a '
                           'launch-jackknife SE (>= 2 launches per seed, >= min_full_blocks full blocks) does not depend on n_eff, which '
                           'is then reported (n_eff_gate_applied False; stats_b.support_gate; pre-freeze decision D1)',
           'v_pt_contract': 'per contract ROI |signed_sq| <= max(z SE, floor) and |energy - 1| <= energy_abs + z SE; all must pass',
           'contract_missing': 'a contract ROI that is missing (view not run, ROI absent or < 64 px, no v_pt) is recorded in contract_missing; '
                               'a missing sphere contract ROI (S_V0 / S_VCS / S_VCC) makes the v_pt contract and contract_ok False; a '
                               'missing LZ_V0 receiver is recorded only',
           'table_semantics': 'sphere views, gated ROI: v_SA[coarse,1] / v_SA[spr,1] vs the WL119A coarse / SPR table (replica k on seed '
                              'k), |signed_sq| <= max(z SE, floor); False on a sphere view -> contract_ok False',
           'contract_fail_reason': 'when contract_ok is False: every failing component (v_pt contract ROI and test, missing sphere contract '
                                   'ROI, table-semantics view and level); None otherwise',
           'order': 'state_size, max gated eps (inf if not evaluable), -level',
           'selection_after_validation': 'ADEQUATE -> the candidate stays selected; INADEQUATE -> the next candidate ADEQUATE with margin '
                                         'in the order, once; when the attempts end without an ADEQUATE candidate selection.candidate is '
                                         'None and selection.last_validated names the last validated candidate (tried: every attempt)',
           'validation': 'held-out lights 128-131, V0 receiver_minus_caustic and ZC floor_caustic: candidate replica k on seed k vs the '
                         'camera class-2 HIGH, pooled over the lights (each light x seed a jackknife group, + table-replica variance); '
                         'ADEQUATE iff both views ADEQUATE, INADEQUATE iff one is INADEQUATE, else INCONCLUSIVE; a planned light whose '
                         'dval files are missing makes that view NOT_EVALUABLE; a light whose ROI is absent or < 64 px is skipped; both '
                         'recorded per view (lights_used / lights_missing / lights_skipped)',
           'H_OUT': 'SUPPORTED iff every candidate is INADEQUATE on >= 1 gated ROI; NOT_SUPPORTED iff a validated candidate is ADEQUATE; '
                    'INCONCLUSIVE otherwise; NOT_EVALUABLE iff contract_ok is False (H_OUT_why: the per-candidate gated-ROI states, '
                    'descriptive)',
           'heldout_attribution': 'descriptive, selection-independent (synthesis #8(g)): held-out C2 lights 128 / 129, V0 '
                                  'receiver_minus_caustic and ZC floor_caustic, WL119A coarse (C2_S, level 1) and SPR (C2s_S, level 4) '
                                  'C2 tables read on the same paths (stageD_b hoattr, camera seed kind hoattr): table replica k on seed k '
                                  'vs the camera class-2 HIGH with the validation metric and SE, per light and pooled over the two lights; '
                                  'three-state labels descriptive; coarse - SPR with the paired launch jackknife (common camera launches) + '
                                  'both table-replica variances (with < min_full_blocks full blocks or < 2 launches on a seed: the two '
                                  'block-bootstrap SEs in quadrature); no hoattr file -> NOT_RUN; some files missing or a pass without '
                                  'the four tables -> PARTIAL (pooled over the lights used; lights_missing / lights_skipped recorded)',
           'null_readout_reference': 'WL119A ref_M_V0_path_h0 on the seed-0 side, h1 on the seed-1 side'}


# ------------------------------------------------------------------------------------------------ statistics (launch jackknife)
def _st(N, Dn, EA, EB):
    """(eps, signed_sq, energy ratio) of pooled sums (vectorised over leading axes): eps = sqrt(max(N, 0) / Dn), N / Dn, EA / EB."""
    N, Dn, EA, EB = [np.asarray(v, np.float64) for v in (N, Dn, EA, EB)]
    eps = np.sqrt(np.maximum(N, 0.0) / np.where(Dn > 0, Dn, np.nan))
    return np.stack([eps, N / np.maximum(Dn, 1e-300), EA / np.maximum(EB, 1e-300)], -1)


def _sums(w, a, b, c, d):
    """Block sums [..., 4] of one part: sum w (a - b)(c - d), sum w b d, sum w (a + c), sum w (b + d) (a, b, c, d: block means)."""
    return np.stack([(w * (a - b) * (c - d)).sum(-1), (w * b * d).sum(-1), (w * (a + c)).sum(-1), (w * (b + d)).sum(-1)], -1)


def full_blocks(m):
    """Blocks entirely inside the ROI m (stats_b.block_ok counts == 64): (bool [nb], counts [nb])."""
    _, cs = SB.block_ok(np.asarray(m, bool))
    return cs >= SB.BLOCK * SB.BLOCK, cs


def lpart(m, X, H, tX=None, tH=None, mX=None, mH=None):
    """Launch part of one comparison on one ROI: per-launch block sums X = [seed 0, seed 1] and H (each [L, nb], one common scale),
    restricted to the blocks entirely inside m; tX / tH = [seed 0, seed 1] table-noise realisations [nb] (block-mean scale) of X or H;
    mX / mH = [seed 0, seed 1] block means [nb] of X or H read at the replica mean (both table replicas read on that seed's paths)."""
    ok, cs = full_blocks(m)
    p = {'X1': np.asarray(X[0], np.float64)[:, ok], 'H1': np.asarray(H[0], np.float64)[:, ok],
         'X2': np.asarray(X[1], np.float64)[:, ok], 'H2': np.asarray(H[1], np.float64)[:, ok], 'w': cs[ok]}
    for nm, v in (('tX', tX), ('tH', tH), ('mX', mX), ('mH', mH)):
        if v is not None:
            p[nm + '1'], p[nm + '2'] = np.asarray(v[0], np.float64)[ok], np.asarray(v[1], np.float64)[ok]
    return p


def ipart(m, x, h):
    """Masked-pixel part (WL119A form): images x = [seed 0, seed 1], h (each [res, res] or [res, res, 3]) and the ROI mask."""
    return {'x1': x[0], 'h1': h[0], 'x2': x[1], 'h2': h[1], 'm': m}


def _jk(parts):
    """Core of the launch jackknife (jk_parts, jk_diff) over the parts with >= 1 block: the pooled statistics th [3] (eps, signed_sq,
    energy ratio), the delete-one-launch values [L, 3] of every jackknife group (part x seed, in part order, seed 0 first), the
    table-replica variance var_t [3] (see jk_parts) and whether a table term exists, the per-block denominators w b d of the pooled
    blocks and the launches per seed of the first part. None without blocks."""
    parts = [p for p in parts if len(p['w'])]
    if not parts:
        return None
    st = []
    for p in parts:
        X1, H1, X2, H2 = (np.asarray(p[k], np.float64) for k in ('X1', 'H1', 'X2', 'H2'))
        st.append((np.asarray(p['w'], np.float64), X1, H1, X2, H2, X1.mean(0), H1.mean(0), X2.mean(0), H2.mean(0)))
    S = [_sums(w, a, b, c, d) for w, _, _, _, _, a, b, c, d in st]
    T = np.sum(S, 0)
    th = _st(*T)
    groups = []; var_t = np.zeros(3); table = False
    for i, (w, X1, H1, X2, H2, a, b, c, d) in enumerate(st):
        L1, L2 = X1.shape[0], X2.shape[0]
        ga = (X1.sum(0)[None] - X1) / (L1 - 1); gb = (H1.sum(0)[None] - H1) / (L1 - 1)
        gc = (X2.sum(0)[None] - X2) / (L2 - 1); gd = (H2.sum(0)[None] - H2) / (L2 - 1)
        for Sl in (_sums(w, ga, gb, c[None], d[None]), _sums(w, a[None], b[None], gc, gd)):
            groups.append(_st(*np.moveaxis(T[None] - S[i][None] + Sl, -1, 0)))      # [L, 3] delete-one-launch values
        for j, key in enumerate(('tX1', 'tH1', 'tX2', 'tH2')):
            t = parts[i].get(key)
            if t is None:
                continue
            table = True; pm = []
            q0 = [a, b, c, d]
            o = (j + 2) % 4                                                  # the same quantity (X or H) on the other seed
            mo = parts[i].get(('mX1', 'mH1', 'mX2', 'mH2')[o])
            if mo is not None:
                q0[o] = mo
            for sg in (1.0, -1.0):
                q = list(q0); q[j] = q[j] + sg * t
                pm.append(_st(*(T - S[i] + _sums(w, *q))))
            var_t += np.nan_to_num(((pm[0] - pm[1]) / 2.0) ** 2)
    den = np.concatenate([w * b * d for w, _, _, _, _, a, b, c, d in st])
    return {'th': th, 'groups': groups, 'var_t': var_t, 'table': table, 'den': den,
            'n_launch': [int(st[0][1].shape[0]), int(st[0][3].shape[0])]}


def _jk_var(groups):
    """Delete-one jackknife variance summed over independent groups (arrays [L_g, ...]): sum_g (L_g - 1) / L_g sum_l (t_gl - mean_g)^2,
    NaN-safe, per trailing statistic."""
    var = np.zeros(np.shape(groups[0])[1:])
    for tl in groups:
        L = tl.shape[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            var += (L - 1) / L * np.nansum((tl - np.nanmean(tl, 0)) ** 2, 0)
    return var


def jk_parts(parts):
    """Debiased block metric pooled over independent parts from per-launch block sums (stats_b.debiased_launch: block means = launch
    means; a / b the seed-0 means of X / H, c / d the seed-1 means): eps, signed_sq and the energy ratio with delete-one-launch jackknife
    SEs (every (part, seed) is one jackknife group; group variances add: the two-sample jackknife of debiased_launch for one part), plus
    the table-replica variance: for every realisation t of a read replica's table noise (tX1 / tH1 / tX2 / tH2), the squared central
    difference (f(+t) - f(-t)) / 2 of each statistic (first order; cross-block correlation of the shared table entries kept). The
    other seed's table-carrying quantity (X2 for tX1, H2 for tH1, X1 for tX2, H1 for tH2) is evaluated at its replica mean (mX / mH)
    when given: its table noise (n0 + n1) / 2 is independent of the realisation (n0 - n1) / sqrt 2, whereas the read replica's own
    noise is not (an upward bias of the table term otherwise). SE components: se_camera (launch jackknife) and se_table (table-replica
    variance; None without a table term)."""
    c = _jk(parts)
    if c is None:
        return None
    th, var_t, den, table = c['th'], c['var_t'], c['den'], c['table']
    var_c = _jk_var(c['groups'])
    se = np.sqrt(var_c + var_t)
    return {'eps': float(th[0]), 'se': float(se[0]), 'se_kind': 'launch_jackknife' + (' + table_replicas' if table else ''),
            'blocks': int(len(den)), 'n_eff': float(den.sum() ** 2 / max((den ** 2).sum(), 1e-300)),
            'signed_sq': float(th[1]), 'signed_sq_se': float(se[1]), 'energy_ratio': float(th[2]), 'energy_se': float(se[2]),
            'se_camera': float(np.sqrt(var_c[0])), 'se_table': float(np.sqrt(var_t[0])) if table else None,
            'n_launch': c['n_launch']}


def jk_diff(parts_a, parts_b):
    """eps(a) - eps(b) of two comparisons read on the same camera launches (the same parts in the same order: the same ROI blocks,
    launches and camera HIGH, different tables) with the paired delete-one-launch jackknife: per jackknife group the delete-one-launch
    values of the difference (the common camera noise enters both terms with the same deleted launch), plus both table-replica
    variances (independent table builds). Returns delta, se (se_camera, se_table), ci95 = delta +- 1.96 se; None without blocks."""
    ca, cb = _jk(parts_a), _jk(parts_b)
    if ca is None or cb is None:
        return None
    if len(ca['groups']) != len(cb['groups']) or any(x.shape != y.shape for x, y in zip(ca['groups'], cb['groups'])):
        raise ValueError('jk_diff: the two comparisons do not share their jackknife groups (parts / launches)')
    var_c = float(_jk_var([x[:, 0] - y[:, 0] for x, y in zip(ca['groups'], cb['groups'])]))
    var_t = float(ca['var_t'][0] + cb['var_t'][0])
    table = bool(ca['table'] or cb['table'])
    d = float(ca['th'][0] - cb['th'][0]); se = math.sqrt(var_c + var_t)
    return {'delta': d, 'se': se, 'ci95': [d - 1.96 * se, d + 1.96 * se],
            'se_kind': 'launch_jackknife (paired: common camera launches)' + (' + table_replicas' if table else ''),
            'se_camera': math.sqrt(var_c), 'se_table': math.sqrt(var_t) if table else None, 'blocks': int(len(ca['den'])),
            'n_launch': ca['n_launch']}


def boot_parts(iparts, n=200, seed=0):
    """The masked-pixel block version (WL119A C1 form; stats_b.blocks) pooled over parts, with the block bootstrap SEs (n resamples of
    the pooled blocks, the same index draw for every statistic)."""
    nums, dens, eas, ebs = [], [], [], []
    for p in iparts:
        a, w, _ = SB.blocks(p['x1'], p['m']); b_, _, _ = SB.blocks(p['h1'], p['m'])
        c, _, _ = SB.blocks(p['x2'], p['m']); d, _, _ = SB.blocks(p['h2'], p['m'])
        nums.append(w * (a - b_) * (c - d)); dens.append(w * b_ * d); eas.append(w * (a + c)); ebs.append(w * (b_ + d))
    nb = int(sum(len(v) for v in nums))
    if nb == 0:
        nan = float('nan')
        return {'eps': nan, 'se': nan, 'se_kind': 'block_bootstrap', 'blocks': 0, 'n_eff': 0.0, 'signed_sq': nan, 'signed_sq_se': nan,
                'energy_ratio': nan, 'energy_se': nan}
    num, den, ea, eb = [np.concatenate(v) for v in (nums, dens, eas, ebs)]

    def f(j):
        return _st(num[j].sum(), den[j].sum(), ea[j].sum(), eb[j].sum())
    v = f(np.arange(nb)); rng = np.random.default_rng(seed)
    bs = np.array([f(rng.integers(0, nb, nb)) for _ in range(n)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        se = np.nanstd(bs, 0)
    return {'eps': float(v[0]), 'se': float(se[0]), 'se_kind': 'block_bootstrap', 'blocks': nb,
            'n_eff': float(den.sum() ** 2 / max((den ** 2).sum(), 1e-300)), 'signed_sq': float(v[1]), 'signed_sq_se': float(se[1]),
            'energy_ratio': float(v[2]), 'energy_se': float(se[2])}


def metric(lparts, iparts):
    """A Stage D comparison pooled over parts: the launch jackknife (jk_parts) on the full blocks when there are >= MIN_FULL of them and
    every part has >= 2 launches per seed; else the masked-pixel block bootstrap (se_kind names the fallback; se_camera / se_table None:
    the bootstrap does not separate them). The bootstrap is always reported (se_bootstrap, eps_masked, blocks_masked)."""
    bt = boot_parts(iparts)
    nfull = int(sum(len(p['w']) for p in lparts))
    two = all(p['X1'].shape[0] >= 2 and p['X2'].shape[0] >= 2 for p in lparts)
    extra = {'se_bootstrap': bt['se'], 'eps_masked': bt['eps'], 'blocks_masked': bt['blocks'], 'blocks_full': nfull}
    if lparts and nfull >= MIN_FULL and two:
        jk = jk_parts(lparts)
        if jk is not None:
            return dict(jk, **extra)
    why = f'< {MIN_FULL} full blocks' if nfull < MIN_FULL else '< 2 launches per seed'
    return dict(bt, **extra, se_kind=f'block_bootstrap (fallback: {why})', se_camera=None, se_table=None)


def metric_diff(lp_a, ip_a, lp_b, ip_b):
    """eps(a) - eps(b) of two Stage D comparisons on the same camera paths (descriptive): the paired launch jackknife (jk_diff) under the
    conditions of metric (>= MIN_FULL full blocks and >= 2 launches per seed on every part); else the difference of the two masked-pixel
    block-bootstrap results with their SEs in quadrature (the shared camera paths ignored; se_kind names the fallback)."""
    nfull = int(sum(len(p['w']) for p in lp_a))
    two = all(p['X1'].shape[0] >= 2 and p['X2'].shape[0] >= 2 for p in list(lp_a) + list(lp_b))
    if lp_a and lp_b and nfull >= MIN_FULL and two:
        r = jk_diff(lp_a, lp_b)
        if r is not None:
            return r
    a, b = boot_parts(ip_a), boot_parts(ip_b)
    why = f'< {MIN_FULL} full blocks' if nfull < MIN_FULL else '< 2 launches per seed'
    d = float(a['eps'] - b['eps']); se = float(math.hypot(a['se'], b['se']))
    return {'delta': d, 'se': se, 'ci95': [d - 1.96 * se, d + 1.96 * se], 'se_kind': f'block_bootstrap in quadrature (fallback: {why})',
            'se_camera': None, 'se_table': None, 'blocks': int(a['blocks']), 'n_launch': None}


def n_eff_gate(r):
    """The n_eff the three-state verdict of row r is gated on (stats_b.support_gate): r's n_eff for a block-bootstrap SE, None for a
    launch-jackknife SE (>= 2 launches per seed on >= MIN_FULL full blocks: n_eff descriptive)."""
    return SB.support_gate(r.get('n_eff'), r.get('se_kind'), r.get('blocks'), r.get('n_launch'))


def verdict(r):
    """Three-state verdict of a Stage D row at TOL with the precision condition SE <= SE_MAX and the support gate (n_eff_gate)."""
    return SB.three_state(r['eps'], r['se'], TOL, n_eff_gate(r), se_max=SE_MAX)


def judge(r):
    """r with its three-state verdict and whether the n_eff support gate applied to it (n_eff_gate_applied)."""
    r['verdict'] = verdict(r)
    r['n_eff_gate_applied'] = n_eff_gate(r) is not None
    return r


# ------------------------------------------------------------------------------------------------ probe views
def pad_launch(pb, L):
    """Probe per-launch block sums [nvar, nl, nb, 2, 3] padded with zero launches to the camera's L launches (launches without reads)."""
    pb = np.asarray(pb)
    if pb.shape[1] < L:
        pb = np.concatenate([pb, np.zeros((pb.shape[0], L - pb.shape[1]) + pb.shape[2:], pb.dtype)], 1)
    return pb


def load_view(root, view):
    import stageD_b as SD
    fs = [root / 'D' / f'pr_{view}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    fix, _, variants, _, _ = SD.VIEWS[view]
    cfg = CB.FIX[fix]
    th = zs[0]['through'] if np.isfinite(zs[0]['through']).any() else None
    R = CB.rois(zs[0]['cls'], zs[0]['P'], cfg, th)
    if 'receiver' in R and 'floor_caustic' in R:
        R['receiver_minus_caustic'] = R['receiver'] & ~R['floor_caustic']
    names = [str(x) for x in zs[0]['probe_names']]
    keep = [int(x) for x in zs[0]['dec_keep']]
    vc = {v[0]: v[4] for v in variants}
    sp = [float(z['spp']) for z in zs]
    V = {'z': zs, 'rois': R, 'names': names, 'keep': keep, 'fix': fix,
         'cls_of': {n: vc.get(n, 1 if (n == 'pt1' or n.startswith('S1_')) else 2) for n in names},
         'pimg': [np.asarray(z['probe_img']) for z in zs], 'dec': [np.asarray(z['dec']) for z in zs],
         'lbk': [int(b) for b in zs[0]['launch_blk_buckets']], 'tabs': [Path(str(t)).name for t in zs[0]['tabs']],
         'rd': [np.asarray(z['rd']) for z in zs]}
    # per-launch block sums on one scale (contribution of the launch to the image block sum): camera and readouts / spp; probes as stored
    V['lblk'] = [np.asarray(z['launch_blk'], np.float64) / sp[k] for k, z in enumerate(zs)]          # [L, nb, n_bk, 3]
    V['lrd'] = [np.asarray(z['launch_rd_blk'], np.float64) / sp[k] for k, z in enumerate(zs)]        # [L, nb, nt, 2, 3]
    V['pblk'] = [pad_launch(z['probe_blk'], V['lblk'][k].shape[0]) for k, z in enumerate(zs)]       # [nvar, L, nb, 2, 3]
    return V


def img(V, k, name):
    """Probe image (sum over the first-lobe slots) of seed k [res, res, 3]."""
    return V['pimg'][k][V['names'].index(name)].astype(np.float64).sum(2)


def lobe(V, k, name, s):
    return V['pimg'][k][V['names'].index(name)][:, :, s].astype(np.float64)


def pblk(V, k, name, s=None):
    """Per-launch 8 x 8-block sums of a probe of seed k [L, nb] (both lobes, or lobe s; RGB summed)."""
    b = V['pblk'][k][V['names'].index(name)].astype(np.float64)
    return b.sum((-2, -1)) if s is None else b[..., s, :].sum(-1)


def cam(V, k, bucket):
    return V['dec'][k][..., V['keep'].index(bucket), :].astype(np.float64)


def cam_blk(V, k, bucket):
    """The camera's per-launch block sums of `bucket` of seed k [L, nb] (RGB summed, probe scale)."""
    return V['lblk'][k][:, :, V['lbk'].index(bucket), :].sum(-1)


def contrast(V, roi, a, b=None, c=None, d=None, ref='pt'):
    """Debiased relative norm of e = a - b (- c + d) (per seed, CRN) normalised by the ref probe (v_pt) of the ROI: X = e + ref vs
    H = ref (the interaction a - b - c + d: X = a - b - c + 2 d), launch jackknife on the full blocks (see metric)."""
    m = V['rois'].get(roi)
    if m is None or m.sum() < 64:
        return None
    sg = [(a, 1.0)] + [(n, -1.0) for n in (b, c) if n] + ([(d, 1.0)] if d else [])
    Hi = [img(V, k, ref) for k in (0, 1)]; Hb = [pblk(V, k, ref) for k in (0, 1)]
    Xi = [sum(s * img(V, k, n) for n, s in sg) + Hi[k] for k in (0, 1)]
    Xb = [sum(s * pblk(V, k, n) for n, s in sg) + Hb[k] for k in (0, 1)]
    return judge(metric([lpart(m, Xb, Hb)], [ipart(m, Xi, Hi)]))


def lobe_error(V, roi, name, s, ref='pt'):
    """Lobe-s part (first glass interaction: 0 reflection, 1 transmission) of name - ref, normalised by the complete ref probe."""
    m = V['rois'].get(roi)
    if m is None or m.sum() < 64:
        return None
    Hi = [img(V, k, ref) for k in (0, 1)]; Hb = [pblk(V, k, ref) for k in (0, 1)]
    Xi = [lobe(V, k, name, s) - lobe(V, k, ref, s) + Hi[k] for k in (0, 1)]
    Xb = [pblk(V, k, name, s) - pblk(V, k, ref, s) + Hb[k] for k in (0, 1)]
    return metric([lpart(m, Xb, Hb)], [ipart(m, Xi, Hi)])


def v_pt_contract(V, roi):
    """v_pt (exact point and direction) vs the camera's own R1 class-2 HIGH on the same reads: |signed_sq| <= max(2.73 SE, 0.01^2) and
    |energy ratio - 1| <= 0.005 + 2.73 SE (launch-jackknife SEs; the contract decision combines the 4 contract ROIs)."""
    m = V['rois'].get(roi)
    if m is None or m.sum() < 64:
        return None
    x = [img(V, k, 'pt') for k in (0, 1)]; h = [cam(V, k, B2) for k in (0, 1)]
    r = metric([lpart(m, [pblk(V, k, 'pt') for k in (0, 1)], [cam_blk(V, k, B2) for k in (0, 1)])], [ipart(m, x, h)])
    ts = max(Z_FW * r['signed_sq_se'], SSQ_FLOOR) if np.isfinite(r['signed_sq_se']) else float('nan')
    ok_s = bool(abs(r['signed_sq']) <= ts)
    ok_e = bool(abs(r['energy_ratio'] - 1) <= CONTRACT['energy_abs'] + Z_FW * r['energy_se'])
    return dict(r, signed_sq_bound=ts, ok_signed_sq=ok_s, ok_energy=ok_e, ok=bool(ok_s and ok_e))


def table_semantics(V, roi):
    """v_SA[L, 1] vs the WL119A table of level L read on the same paths (class-2 reads; table replica k on seed k): debiased signed_sq
    within max(2.73 SE, 0.01^2); SE: launch jackknife + the table-replica variance of the readouts. None when the view reads no table."""
    m = V['rois'].get(roi)
    if m is None or m.sum() < 64 or not V['tabs']:
        return None
    checks = {}
    for lv, pname, pat in TS_CHECKS:
        files = [pat.format(k) for k in (0, 1)]
        if pname not in V['names'] or V['cls_of'].get(pname) != 2 or not all(f in V['tabs'] for f in files):
            continue
        ti = [V['tabs'].index(f) for f in files]
        x = [img(V, k, pname) for k in (0, 1)]
        h = [V['rd'][k][..., ti[k], 1, :].astype(np.float64) for k in (0, 1)]          # table replica k on seed k, class-2 slot
        rl = [V['lrd'][k][:, :, :, 1, :].sum(-1) for k in (0, 1)]                        # [L, nb, nt] class-2 readouts
        hb = [rl[k][:, :, ti[k]] for k in (0, 1)]
        th = [(rl[k][:, :, ti[k]] - rl[k][:, :, ti[1 - k]]).mean(0) / SQ2 for k in (0, 1)]   # noise realisation of replica k
        mh = [((rl[k][:, :, ti[0]] + rl[k][:, :, ti[1]]) / 2.0).mean(0) for k in (0, 1)]     # replica-mean read on seed k
        r = metric([lpart(m, [pblk(V, k, pname) for k in (0, 1)], hb, tH=th, mH=mh)], [ipart(m, x, h)])
        ev = bool(np.isfinite(r['signed_sq']) and np.isfinite(r['signed_sq_se']))
        r['signed_sq_bound'] = max(Z_FW * r['signed_sq_se'], SSQ_FLOOR) if ev else float('nan')
        r['ok'] = bool(abs(r['signed_sq']) <= r['signed_sq_bound']) if ev else None
        r['tables'] = files
        checks[lv] = r
    if not checks:
        return None
    oks = [v['ok'] for v in checks.values()]
    ok = False if any(o is False for o in oks) else (True if all(o is True for o in oks) else None)
    return {'checks': checks, 'ok': ok, 'roi': roi}


def class2_share(V, roi):
    m = V['rois'].get(roi)
    if m is None:
        return None
    hi = sum(SB.lum(cam(V, k, 2 + 6 + 2) + cam(V, k, 2 + 6 + 5))[m].sum() for k in (0, 1))
    c2 = sum(SB.lum(cam(V, k, B2))[m].sum() for k in (0, 1))
    return float(c2 / max(hi, 1e-300))


def cand_name(nm, m):
    return f'SA_{nm}_m{m}'


def fin(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(x)


SE_KEYS = ('eps', 'se', 'se_camera', 'se_table', 'se_bootstrap', 'se_kind', 'n_eff', 'n_eff_gate_applied', 'blocks', 'n_launch',
           'verdict', 'signed_sq', 'signed_sq_se', 'ok')
CONTRACT_KEYS = ('ok', 'ok_signed_sq', 'ok_energy', 'signed_sq', 'signed_sq_se', 'signed_sq_bound', 'energy_ratio', 'energy_se',
                 'n_eff', 'blocks', 'se_kind', 'se_camera')


def se_components(x):
    """The value, SE and SE components of a Stage D row (se_camera: launch jackknife of the camera and probe Monte Carlo noise; se_table:
    the table-replica variance, None without actual tables; se_bootstrap: the masked-pixel block bootstrap)."""
    return {k: x.get(k) for k in SE_KEYS if k in x} if isinstance(x, dict) else None


def contract_summary(c):
    """The decision fields of a v_pt contract row (the R1 event-2 readout contract: v_pt vs the camera's own R1 class-2 HIGH)."""
    return {k: c.get(k) for k in CONTRACT_KEYS} if c else None


def q4_inputs(row, roi):
    """What the Q4 'R1 event-2 readout contract' and 'Monte Carlo table and camera noise' rows need for a gated sphere ROI (D14): the
    ROI's v_pt contract result (readout_contract), the SE components of every candidate row e[SA_*] (the decisive rows; probe-based
    cell averages, so se_table is None and se_camera carries the camera and probe noise), of the other contrasts (e[S_*], e[A_*],
    e[Aloc_m1], interaction[*]) and of the table-semantics checks (actual WL119A tables: se_table). None when the ROI is missing."""
    if row is None:
        return None
    is_c = lambda k, x: isinstance(x, dict) and (k.startswith('e[') or k.startswith('interaction['))
    ts = {lv: se_components(x) for lv, x in (((row.get('table_semantics') or {}).get('checks')) or {}).items()}
    return {'roi': roi, 'readout_contract': contract_summary(row.get('v_pt_contract')),
            'candidates': {k: se_components(x) for k, x in row.items() if is_c(k, x) and k.startswith('e[SA_')},
            'contrasts': {k: se_components(x) for k, x in row.items() if is_c(k, x) and not k.startswith('e[SA_')},
            'table_semantics': ts or None}


def view_block(root, view):
    """Per ROI of a probe view (>= 64 px): class-2 share of HIGH, the v_pt contract, every contrast e[*] (vs pt) and interaction[*] with
    its three-state verdict, the lobe split of the coarse candidate, the class-1 contrasts e1[*], and on the view's gated ROI the
    table-semantics check; plus q4_inputs for the gated sphere ROI (also on the conditional views), probe exhaustion and read counts."""
    V = load_view(root, view)
    if V is None:
        return None
    out = {'rois': {}}
    c2 = [n for n in V['names'] if V['cls_of'][n] == 2]
    c1 = [n for n in V['names'] if V['cls_of'][n] == 1]
    gated = dict(SPH_GATED).get(view)
    for roi in V['rois']:
        if V['rois'][roi].sum() < 64:
            continue
        r = {'class2_share_of_HIGH': class2_share(V, roi), 'npix': int(V['rois'][roi].sum())}
        if 'pt' in c2:
            r['v_pt_contract'] = v_pt_contract(V, roi)
            for n in c2:
                if n != 'pt':
                    r[f'e[{n}]'] = contrast(V, roi, n, 'pt')
            for nmL, lev in (('coarse', 1), ('spr', 4), ('f8', 8)):
                for mm in (1, 4, 16):
                    sa, s_, a_ = cand_name(nmL, mm), f'S_{nmL}', f'A_{nmL}_m{mm}'
                    if sa in c2 and s_ in c2 and a_ in c2:
                        r[f'interaction[{nmL},{mm}]'] = contrast(V, roi, sa, s_, a_, 'pt')
            # lobe split of the coarse candidate's error (first glass lobe: reflection / transmission)
            if 'SA_coarse_m1' in c2:
                for s, ln in ((0, 'reflection'), (1, 'transmission')):
                    le = lobe_error(V, roi, 'SA_coarse_m1', s)
                    r[f'lobe_error_coarse[{ln}]'] = le['eps'] if le and np.isfinite(le['eps']) else None
                    r[f'lobe_error_coarse_stats[{ln}]'] = le
        if 'pt1' in c1:
            for n in c1:
                if n != 'pt1':
                    r[f'e1[{n}]'] = contrast(V, roi, n, 'pt1', ref='pt1')
        if roi == gated:
            ts = table_semantics(V, roi)
            r['table_semantics'] = ts; r['table_semantics_ok'] = ts['ok'] if ts else None
        out['rois'][roi] = r
    g = out['rois'].get(gated) if gated else None
    out['table_semantics_ok'] = g.get('table_semantics_ok') if g else None
    q = dict(SPH_GATED).get(BASE_VIEW.get(view, view))                   # the gated sphere ROI of this view (or of its base view)
    out['q4_inputs'] = q4_inputs(out['rois'].get(q), q) if q else None
    ex = [np.asarray(z['probe_exhausted'], np.float64) for z in V['z']]
    out['exhausted'] = {n: float(ex[0][i]) for i, n in enumerate(V['names'])}
    out['exhausted_by_seed'] = {n: [float(ex[0][i]), float(ex[1][i])] for i, n in enumerate(V['names'])}
    out['n_reads'] = V['z'][0]['n_reads'].tolist(); out['zneg_frac'] = float(V['z'][0]['zneg_frac'])
    return out


def null_readout(root):
    """(v) on M@V0: R1 counting with M's own coarse tables vs R1n counting with N's coarse tables (null object transparent), each vs
    its own camera HIGH (component error, class-0 reads: non-dielectric x2) and as complete transport (rule LOW + readout) vs the WL119A
    path reference P: half h0 on the seed-0 side, half h1 on the seed-1 side (independent references in the debiased product). SE:
    launch jackknife over the camera launches (P fixed) + the table-replica variance of the readouts."""
    fs = [root / 'D' / f'null_s{k}.npz' for k in (0, 1)]
    A = root / 'wl119a' / 'A'
    ph = [A / f'ref_M_V0_path_h{k}.npy' for k in (0, 1)]
    if not all(f.exists() for f in fs + ph):
        return None
    zs = [np.load(f) for f in fs]
    import stageA_b as SA
    import stageD_b as SD
    rois = SA.roi_masks(root, 'M', 'V0')
    d = [z['dec'].astype(np.float64) for z in zs]
    sp = [float(z['spp']) for z in zs]
    P = [np.load(f).astype(np.float64) for f in ph]                                   # h0 with seed 0, h1 with seed 1
    out = {}
    for rule, key, r in (('R1', 'rd_R1', 1), ('R1n', 'rd_R1n', 3)):
        hb = [2 + r * 6 + 2, 2 + r * 6 + 5]; lb = [2 + r * 6 + q for q in (0, 1, 3, 4)]
        x = [zs[k][key][..., k, :, :].sum(2).astype(np.float64) for k in (0, 1)]          # table replica k on seed k (both classes)
        h = [d[k][..., hb, :].sum(2) for k in (0, 1)]
        low = [d[k][..., lb, :].sum(2) + d[k][..., 1, :] for k in (0, 1)]
        # per-launch block sums / spp: buckets (total, HIGH by address class 1..3 of the rule); readouts of the two table replicas
        bl = [zs[k][f'blk_{rule}'].astype(np.float64) / sp[k] for k in (0, 1)]           # [L, nb, 4, 3]
        rb = [zs[k][f'rdblk_{rule}'].astype(np.float64).sum((-2, -1)) / sp[k] for k in (0, 1)]   # [L, nb, 2 replicas]
        XL = [rb[k][:, :, k] for k in (0, 1)]
        tX = [(rb[k][:, :, k] - rb[k][:, :, 1 - k]).mean(0) / SQ2 for k in (0, 1)]
        mXr = [((rb[k][:, :, 0] + rb[k][:, :, 1]) / 2.0).mean(0) for k in (0, 1)]          # replica-mean readout on seed k
        HL = [bl[k][:, :, 1:].sum((-2, -1)) for k in (0, 1)]                              # HIGH = sum over the address classes
        LL = [bl[k][:, :, 0].sum(-1) - HL[k] for k in (0, 1)]                              # total - HIGH = LOW + EMITVIS
        PL = [np.repeat(SD.blocks(P[k]).sum(-1)[None] / bl[k].shape[0], bl[k].shape[0], 0) for k in (0, 1)]
        rows = {}
        for roi in ('receiver', 'floor_caustic', 'walls', 'ceiling'):
            m = rois.get(roi)
            if m is None or m.sum() < 64:
                continue
            comp = metric([lpart(m, XL, HL, tX=tX, mX=mXr)], [ipart(m, x, h)])
            full = metric([lpart(m, [LL[k] + XL[k] for k in (0, 1)], PL, tX=tX, mX=[LL[k].mean(0) + mXr[k] for k in (0, 1)])],
                          [ipart(m, [low[k] + x[k] for k in (0, 1)], P)])
            rows[roi] = {'component': comp, 'complete_vs_P': full}
        out[rule] = rows
    return out


def summarize_candidates(views, cond):
    """Per candidate and gated sphere ROI: the error of v_SA[L, m] vs v_pt (the whole contrast row: three-state verdict, eps, SE and its
    components se_camera / se_table, n_eff and n_eff_gate_applied), the reference probe view (the conditional view for a conditional
    candidate) and that view's v_pt contract on the ROI (reference_v_pt_contract, descriptive), and the selection rule."""
    res = {}
    allc = CANDS + (CANDS_COND if cond else [])
    for nmL, lev, mm in allc:
        row = {}
        for view, roi in SPH_GATED:
            rv = COND_VIEW[view] if (nmL, lev, mm) in CANDS_COND else view
            vb = views.get(rv)
            r = (vb or {}).get('rois', {}).get(roi)
            g = views.get(view, {}).get('rois', {}).get(roi) if views.get(view) else None
            share = g['class2_share_of_HIGH'] if g else None
            if share is not None and share < CLASS2_SHARE_MIN:
                row[f'{view}:{roi}'] = {'gated': False, 'class2_share': share}; continue
            e = r.get(f'e[{cand_name(nmL, mm)}]') if r else None
            miss = {'verdict': 'NOT_EVALUABLE', 'why': f'contrast missing (view {rv} not run, ROI absent or < 64 px, or no probe '
                                                         f'{cand_name(nmL, mm)})'}
            row[f'{view}:{roi}'] = {'gated': True, 'class2_share': share, **(e or miss), 'reference_view': rv,
                                    'reference_v_pt_contract': contract_summary((r or {}).get('v_pt_contract'))}
        g_rows = [v for v in row.values() if v.get('gated')]
        adequate = bool(g_rows) and all(v['verdict'] == 'ADEQUATE' and v['eps'] + v['se'] <= TOL for v in g_rows)
        inadequate_any = any(v['verdict'] == 'INADEQUATE' for v in g_rows)
        evaluable = bool(g_rows) and all(v['verdict'] != 'NOT_EVALUABLE' and v.get('eps') is not None and np.isfinite(v['eps']) for v in g_rows)
        res[f'{nmL}_m{mm}'] = {'level': lev, 'm': mm, 'state_size': int({1: 32, 4: 512, 8: 2048}[lev] * C.NB * mm), 'rois': row,
                               'adequate_all_gated_with_margin': adequate, 'inadequate_on_some_gated': inadequate_any,
                               'max_gated_eps': float(max(v['eps'] for v in g_rows)) if evaluable else None}
    return res


def order_key(kv):
    """Candidate order: (state size, max gated eps (inf if not evaluable), -level): lower eps first, then spatial before angular."""
    v = kv[1]
    return (v['state_size'], v['max_gated_eps'] if v.get('max_gated_eps') is not None else float('inf'), -v['level'])


def contract_state(views):
    """The select step's interpretability contract (frozen rules; records of D6 / D12): the v_pt contract per present contract ROI
    (contract), the missing contract ROIs with the reason (contract_missing), v_pt_contract_ok (every present contract ROI passes both
    tests and no sphere contract ROI is missing; a missing LZ_V0 receiver is recorded only), the table semantics per sphere view
    (table_semantics; False on a sphere view fails the contract; a missing / unevaluable check is recorded in table_semantics_missing
    and does not), contract_ok, and contract_fail_reason (every failing component; None when contract_ok)."""
    contract, missing = {}, {}
    for v, r in CONTRACT_ROIS:
        key = f'{v}:{r}'
        vb = views.get(v)
        row = (vb or {}).get('rois', {}).get(r)
        if vb is None:
            missing[key] = 'view not run (probe files missing)'
        elif row is None:
            missing[key] = 'ROI absent or < 64 px'
        elif not row.get('v_pt_contract'):
            missing[key] = 'no v_pt contract (no pt probe in the view)'
        else:
            contract[key] = row['v_pt_contract']
    sph_missing = [f'{v}:{r}' for v, r in SPH_GATED if f'{v}:{r}' in missing]
    v_pt_ok = bool(contract) and all(c['ok'] for c in contract.values()) and not sph_missing
    tsv = {v: views[v].get('table_semantics_ok') for v, _ in SPH_GATED if v in views}
    ts_ok = False if any(o is False for o in tsv.values()) else (True if tsv and all(o is True for o in tsv.values()) else None)
    ts_missing = {v: ('view not run' if v not in views else 'not evaluable (no evaluable table check on the gated ROI)')
                  for v, _ in SPH_GATED if tsv.get(v) is None}
    contract_ok = bool(v_pt_ok and ts_ok is not False)
    reasons = []
    for key, c in contract.items():
        if not c['ok']:
            tests = [t for t, ok in (('signed_sq', c.get('ok_signed_sq')), ('energy ratio', c.get('ok_energy'))) if not ok]
            reasons.append(f'v_pt contract failed on {key} ({", ".join(tests)})')
    reasons += [f'v_pt contract ROI missing: {k} ({missing[k]})' for k in sph_missing]
    for v, roi in SPH_GATED:
        if tsv.get(v) is False:
            chk = (((views[v]['rois'].get(roi) or {}).get('table_semantics') or {}).get('checks')) or {}
            reasons.append(f'table semantics failed on {v}:{roi} ({", ".join(lv for lv, x in chk.items() if x.get("ok") is False)})')
    if not contract_ok and not reasons:
        reasons.append('v_pt contract not established (no contract ROI)')
    return {'contract': contract, 'contract_missing': missing, 'v_pt_contract_ok': v_pt_ok, 'table_semantics': tsv,
            'table_semantics_missing': ts_missing, 'table_semantics_ok': ts_ok, 'contract_ok': contract_ok,
            'contract_fail_reason': None if contract_ok else '; '.join(reasons)}


def h_out_why(out, h_out):
    """Why H_OUT has its label (D4; the frozen H_OUT rule is unchanged): per candidate the state of every gated sphere ROI
    (per_candidate); the candidates INADEQUATE on a gated ROI and where (inadequate); the gated ROIs NOT_EVALUABLE / PRECISION_LIMITED
    and the candidates concerned (not_evaluable / precision_limited); per candidate the gated ROIs that block its selection (not ADEQUATE
    with eps + 1 SE <= tol), with state, eps, SE, n_eff and SE kind (selection_blocked_by); the candidates INADEQUATE on no gated ROI
    (they keep H_OUT from SUPPORTED) and those of them blocked by a NOT_EVALUABLE gated ROI; selection and validation verdicts; text."""
    cands = out.get('candidates') or {}
    per, inad, ne, pl, blocked = {}, {}, {}, {}, {}
    for name, c in cands.items():
        st = {}
        for key, row in (c.get('rois') or {}).items():
            if not row.get('gated'):
                st[key] = 'not gated (class-2 share below the minimum)'
                continue
            v = row.get('verdict'); st[key] = v
            if v == 'INADEQUATE':
                inad.setdefault(name, []).append(key)
            elif v == 'NOT_EVALUABLE':
                ne.setdefault(key, []).append(name)
            elif v == 'PRECISION_LIMITED':
                pl.setdefault(key, []).append(name)
            eps, se = row.get('eps'), row.get('se')
            if not (v == 'ADEQUATE' and fin(eps) and fin(se) and eps + se <= TOL):
                blocked.setdefault(name, []).append({'roi': key, 'state': v if v != 'ADEQUATE' else 'ADEQUATE without margin (eps + 1 SE > tol)',
                                                     'eps': eps, 'se': se, 'n_eff': row.get('n_eff'), 'se_kind': row.get('se_kind')})
        per[name] = st
    not_inad = [n for n, c in cands.items() if not c.get('inadequate_on_some_gated')]
    ne_blocked = [n for n in not_inad if any(b['state'] == 'NOT_EVALUABLE' for b in blocked.get(n, []))]
    sel = out.get('selection') or {}
    val = {k: v.get('verdict') for k, v in (out.get('validation') or {}).items()}
    if h_out == 'NOT_EVALUABLE':
        text = f'Stage D not interpretable (contract_ok False): {out.get("contract_fail_reason") or "v_pt contract / table semantics"}'
    elif h_out == 'SUPPORTED':
        text = 'every candidate is INADEQUATE on >= 1 gated ROI: ' + '; '.join(f'{n} ({", ".join(r)})' for n, r in inad.items())
    elif h_out == 'NOT_SUPPORTED':
        text = 'validated ADEQUATE: ' + ', '.join(k for k, v in val.items() if v == 'ADEQUATE')
    else:
        text = 'INADEQUATE on no gated ROI: ' + (', '.join(not_inad) or 'none')
        if val:
            text += '; validation: ' + ', '.join(f'{k} {v}' for k, v in val.items())
        elif sel.get('candidate'):
            text += f'; selected {sel["candidate"]["name"]}, validation not run yet'
        else:
            text += '; no candidate selected (blockers: ' + '; '.join(
                f'{n}: ' + ', '.join(f'{b["roi"]} {b["state"]}' for b in blocked[n]) for n in not_inad if blocked.get(n)) + ')'
    return {'label': h_out, 'rule': RULES_D['H_OUT'], 'text': text, 'per_candidate': per, 'inadequate': inad, 'not_evaluable': ne,
            'precision_limited': pl, 'candidates_not_inadequate': not_inad, 'selection_blocked_by': blocked,
            'selection_blocked_by_not_evaluable': ne_blocked, 'selected': (sel.get('candidate') or {}).get('name'),
            'tried': sel.get('tried'), 'last_validated': sel.get('last_validated'), 'validation': val,
            'contract_ok': out.get('contract_ok'), 'contract_fail_reason': out.get('contract_fail_reason')}


def heldout_summary(ho):
    """Compact held-out replication for the summary line: state and, per view, pooled [eps, verdict] per table and [delta, SE] of
    coarse - SPR (4 decimals)."""
    if not ho or ho.get('state') == 'NOT_RUN':
        return {'state': (ho or {}).get('state', 'NOT_RUN')}
    r4 = lambda x: round(float(x), 4) if fin(x) else None
    out = {'state': ho['state']}
    for view, b in (ho.get('per_view') or {}).items():
        p = b.get('pooled') or {}
        out[view] = {t: [r4(p[t].get('eps')), p[t].get('verdict')] for t in HO_TABLES if p.get(t)}
        if p.get('coarse_minus_spr'):
            out[view]['coarse_minus_spr'] = [r4(p['coarse_minus_spr'].get('delta')), r4(p['coarse_minus_spr'].get('se'))]
    return out


def main(root, mode):
    root = Path(root)
    import stageD_b as SD
    fn = root / 'D' / 'stageD.json'
    prev = json.loads(fn.read_text()) if fn.exists() else {}
    if mode == 'select':
        views = {v: view_block(root, v) for v in SD.VIEWS}
        views = {k: v for k, v in views.items() if v is not None}
        cond_run = any(c in views for c in COND_VIEW.values())
        cs = contract_state(views)
        contract_ok = cs['contract_ok']
        cands = summarize_candidates(views, cond_run)
        base_ok = [k for k, v in cands.items() if v['adequate_all_gated_with_margin'] and (v['level'], v['m']) in [(c[1], c[2]) for c in CANDS]]
        need_cond = bool(not base_ok and not cond_run and contract_ok)
        order = sorted(cands.items(), key=order_key)
        sel = next(({'name': k, 'level': v['level'], 'm': v['m']} for k, v in order if v['adequate_all_gated_with_margin']), None)
        exh = {v: max([max(x) for x in b['exhausted_by_seed'].values()] or [0.0]) for v, b in views.items()}
        out = {'rules': RULES_D, 'views': views, **cs, 'probe_exhaustion_max': exh, 'candidates': cands,
               'need_conditional_views': need_cond, 'conditional_views_run': cond_run, 'null_readout': null_readout(root),
               'selection': {'candidate': sel, 'tried': [sel['name']] if sel else [], 'last_validated': None, 'order': [k for k, _ in order]},
               'validation': {}, 'validation_done': False}
        if need_cond:
            (root / 'D' / 'cond_views.json').write_text(json.dumps(list(COND_VIEW.values())))
    else:
        # validation of the selected candidate; INADEQUATE -> the next candidate ADEQUATE with margin in the order, once; attempts that
        # end without an ADEQUATE candidate leave selection.candidate None (last_validated: the last validated candidate)
        out = prev
        sel = out['selection']['candidate']
        if sel:
            val = validate(root, sel)
            out['validation'][sel['name']] = val
            out['selection']['last_validated'] = sel['name']
            nxt = None
            if val['verdict'] == 'INADEQUATE' and len(out['selection']['tried']) < 2:
                order = out['selection']['order']; cands = out['candidates']
                nxt = next(({'name': k, 'level': cands[k]['level'], 'm': cands[k]['m']} for k in order[order.index(sel['name']) + 1:]
                            if cands[k]['adequate_all_gated_with_margin']), None)
            if val['verdict'] == 'ADEQUATE':
                out['validation_done'] = True
            elif nxt:
                out['selection']['candidate'] = nxt
                out['selection']['tried'].append(nxt['name'])
                out['validation_done'] = False
            else:
                out['selection']['candidate'] = None
                out['validation_done'] = True
    out['heldout_attribution'] = heldout_attribution(root)
    # H_OUT (frozen): SUPPORTED iff every candidate is INADEQUATE on >= 1 gated ROI; NOT SUPPORTED for the selected candidate iff validated
    # ADEQUATE; INCONCLUSIVE otherwise; NOT_EVALUABLE iff contract_ok False (H_OUT_why: the reasons, descriptive)
    if not out['contract_ok']:
        h_out = 'NOT_EVALUABLE'
    elif all(v['inadequate_on_some_gated'] for v in out['candidates'].values()):
        h_out = 'SUPPORTED'
    elif any(v.get('verdict') == 'ADEQUATE' for v in out['validation'].values()):
        h_out = 'NOT_SUPPORTED'
    else:
        h_out = 'INCONCLUSIVE'
    out['H_OUT'] = h_out
    out['H_OUT_why'] = h_out_why(out, h_out)
    vsel = [k for k, v in out['validation'].items() if v.get('verdict') == 'ADEQUATE']
    exh = out.get('probe_exhaustion_max') or {}
    out['summary'] = {'contract_ok': out['contract_ok'], 'v_pt_contract_ok': out.get('v_pt_contract_ok'),
                      'table_semantics_ok': out.get('table_semantics_ok'), 'contract_fail_reason': out.get('contract_fail_reason'),
                      'contract_missing': sorted(out.get('contract_missing') or {}), 'H_OUT': h_out, 'H_OUT_why': out['H_OUT_why']['text'],
                      'selected': (out['selection']['candidate'] or {}).get('name'), 'tried': out['selection'].get('tried'),
                      'last_validated': out['selection'].get('last_validated'), 'validated_adequate': vsel,
                      'validation_verdicts': {k: v.get('verdict') for k, v in out['validation'].items()},
                      'need_conditional_views': out['need_conditional_views'], 'probe_exhaustion_max': max(exh.values()) if exh else None,
                      'heldout_attribution': heldout_summary(out['heldout_attribution'])}
    tmp = root / 'D' / 'stageD.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, fn)
    print(json.dumps(out['summary']), flush=True)


# ------------------------------------------------------------------------------------------------ readout passes (validation, held-out)
def readout_rois(z, cfg):
    """ROI masks of a readout pass (stageD_b.readout_pass: class map and hit points of its camera) on the sphere configuration cfg
    (common_d01.rois), plus the receiver minus the floor caustic."""
    R = C.rois(z['cls'], z['P'], cfg)
    if 'receiver' in R and 'floor_caustic' in R:
        R['receiver_minus_caustic'] = R['receiver'] & ~R['floor_caustic']
    return R


def readout_data(zs):
    """The arrays of a pair of readout passes (seed 0, seed 1; stageD_b.readout_pass) shared by every table read on them, per seed: the
    camera's own R1 class-2 HIGH image h [res, res, 3] and its per-launch block sums hl [L, nb], the per-launch class-2 readout block
    sums rl [L, nb, n_tables] (both / spp: the per-launch contribution scale) and the readout images rd [res, res, n_tables, 2, 3]."""
    keep = [int(x) for x in zs[0]['dec_keep']]
    b2 = keep.index(B2); ib = [int(x) for x in zs[0]['blk_buckets']].index(B2)
    sp = [float(z['spp']) for z in zs]
    return {'h': [zs[k]['dec'][..., b2, :].astype(np.float64) for k in (0, 1)],
            'hl': [zs[k]['launch_blk'][:, :, ib, :].astype(np.float64).sum(-1) / sp[k] for k in (0, 1)],
            'rl': [zs[k]['launch_rd_blk'][:, :, :, 1, :].astype(np.float64).sum(-1) / sp[k] for k in (0, 1)],
            'rd': [zs[k]['rd'] for k in (0, 1)]}


def readout_parts(d, m, pair):
    """Launch part and masked-pixel part (lpart, ipart) of 'a replicated table vs the camera's class-2 HIGH' on ROI m, the per-light
    metric of the validation and of the held-out replication: pair = (table index of replica 0, of replica 1) in the pass; table
    replica k read on seed k (class-2 reads; the debiased product of independent replicas and camera seeds), the noise realisation
    (r_k - r_(1-k)) / sqrt 2 of the replica read on seed k (the readout difference on the same launches: the table-replica variance)
    and the replica-mean readout (r0 + r1) / 2 of seed k (the other seed's term in that variance; jk_parts)."""
    rl, i = d['rl'], pair
    lp = lpart(m, [rl[k][:, :, i[k]] for k in (0, 1)], d['hl'],
               tX=[(rl[k][:, :, i[k]] - rl[k][:, :, i[1 - k]]).mean(0) / SQ2 for k in (0, 1)],
               mX=[((rl[k][:, :, i[0]] + rl[k][:, :, i[1]]) / 2.0).mean(0) for k in (0, 1)])
    return lp, ipart(m, [d['rd'][k][..., i[k], 1, :].astype(np.float64) for k in (0, 1)], d['h'])


def roi_skip(m, roi):
    """Reason a readout-pass ROI is skipped (absent or < 64 px), else None."""
    if m is None:
        return f'ROI {roi} absent'
    return f'ROI {roi} has {int(m.sum())} px (< 64)' if m.sum() < 64 else None


def validate(root, sel):
    """Candidate tables (2 replicas) read on held-out lights 128-131 (V0: receiver minus caustic; ZC: the caustic) vs the camera class-2
    HIGH, pooled over the four lights per view (debiased: table replica 0 on seed 0, replica 1 on seed 1; readout_parts); SE: launch
    jackknife over the per-launch block sums of the readouts and of the camera HIGH (every light x seed one jackknife group) + the
    table-replica variance (realisation (r0 - r1) / sqrt 2 of the readout difference on the same launches, per light and replica);
    three-state at tol 0.05 with SE <= 0.015 for ADEQUATE (support gate of verdict). The WL119A coarse oracle tables are read on the same
    paths (reference row, per light). Per view: lights_used; lights_missing (dval files missing: the view is NOT_EVALUABLE, it is never
    pooled over fewer planned lights); lights_skipped (ROI absent or < 64 px: skipped from the pool); with reasons."""
    import stageD_b as SD
    rows = {}
    verdicts = []
    for view, roi in VAL_VIEWS:
        LP = []; IP = []; per = {}; used = []; missing = {}; skipped = {}
        for li in VAL_LIGHTS:
            fs = [root / 'D' / f'dval_l{li}_{view}_L{sel["level"]}_m{sel["m"]}_s{k}.npz' for k in (0, 1)]
            if not all(f.exists() for f in fs):
                missing[li] = 'dval file missing: ' + ', '.join(f.name for f in fs if not f.exists())
                continue
            zs = [np.load(f) for f in fs]
            m = readout_rois(zs[0], SD.c2_cfg(root, li)).get(roi)
            if roi_skip(m, roi):
                skipped[li] = roi_skip(m, roi)
                continue
            d = readout_data(zs)
            cand, ci = readout_parts(d, m, (0, 1))          # candidate replica k on seed k
            orac, oi = readout_parts(d, m, (2, 3))          # WL119A coarse oracle (reference row)
            per[li] = {'candidate': metric([cand], [ci]), 'oracle_coarse': metric([orac], [oi])}
            LP.append(cand); IP.append(ci); used.append(li)
        rec = {'lights_planned': list(VAL_LIGHTS), 'lights_used': used, 'lights_missing': missing, 'lights_skipped': skipped}
        if missing or not LP:
            why = ('planned light(s) missing: ' + ', '.join(str(li) for li in missing)) if missing else 'no light has the ROI'
            rows[view] = dict(rec, verdict='NOT_EVALUABLE', why=why, per_light=per)
            verdicts.append('NOT_EVALUABLE')
            continue
        r = metric(LP, IP)
        v = verdict(r)
        rows[view] = dict(rec, eps_pooled=r['eps'], se=r['se'], blocks=r['blocks'], n_eff=r['n_eff'], verdict=v, per_light=per,
                          se_kind=r['se_kind'], se_camera=r.get('se_camera'), se_table=r.get('se_table'),
                          n_eff_gate_applied=n_eff_gate(r) is not None, pooled=r)
        verdicts.append(v)
    if all(v == 'ADEQUATE' for v in verdicts):
        verdict_ = 'ADEQUATE'
    elif any(v == 'INADEQUATE' for v in verdicts):
        verdict_ = 'INADEQUATE'
    else:
        verdict_ = 'INCONCLUSIVE'
    return {'views': rows, 'verdict': verdict_}


def heldout_attribution(root):
    """Held-out replication of the table attribution (descriptive, selection-independent; synthesis #8(g), pre-freeze decision D3). On
    the WL119A C2 configurations of held-out lights HO_LIGHTS (128, 129), per view (V0: receiver_minus_caustic, ZC: floor_caustic, as
    validate), the WL119A coarse (C2_S, level 1) and SPR (C2s_S, level 4) C2 tables read on the same camera paths (D/hoattr_l<li>_<view>
    _s<k>.npz; stageD_b hoattr) vs the camera's own class-2 HIGH, per light and pooled over the lights: the validation metric
    (readout_parts: table replica k on seed k; launch jackknife, each light x seed a group, + the table-replica variance with the
    replica-mean terms), its three-state label (descriptive; support gate as everywhere) and the coarse - SPR difference (metric_diff:
    paired launch jackknife on the common camera launches + both table-replica variances). Records per view the lights used / missing
    (files) / skipped (ROI absent or < 64 px) with reasons, per light the read-miss fraction of every table (patch-less or back-face
    reads) and the table sources. No D/hoattr file -> {'state': 'NOT_RUN'}; some missing -> state 'PARTIAL' (pooled over the rest)."""
    import stageD_b as SD
    root = Path(root)
    fnm = lambda li, view, k: root / 'D' / f'hoattr_l{li}_{view}_s{k}.npz'
    if not any(fnm(li, view, k).exists() for li in HO_LIGHTS for view, _ in HO_VIEWS for k in (0, 1)):
        return {'state': 'NOT_RUN'}
    per_view, src, complete = {}, {}, True
    for view, roi in HO_VIEWS:
        parts = {t: ([], []) for t in HO_TABLES}
        per, used, missing, skipped = {}, [], {}, {}
        for li in HO_LIGHTS:
            fs = [fnm(li, view, k) for k in (0, 1)]
            if not all(f.exists() for f in fs):
                missing[li] = 'hoattr file missing: ' + ', '.join(f.name for f in fs if not f.exists())
                complete = False
                continue
            zs = [np.load(f) for f in fs]
            m = readout_rois(zs[0], SD.c2_cfg(root, li)).get(roi)
            if roi_skip(m, roi):
                skipped[li] = roi_skip(m, roi)
                continue
            names = [str(x) for x in zs[0]['tables']]
            lack = [f'{t}_r{q}' for t in HO_TABLES for q in (0, 1) if f'{t}_r{q}' not in names]
            if lack:
                skipped[li] = 'tables missing in the pass: ' + ', '.join(lack)
                complete = False
                continue
            d = readout_data(zs)
            row, lp = {'npix': int(m.sum())}, {}
            for t in HO_TABLES:
                lp[t] = readout_parts(d, m, (names.index(f'{t}_r0'), names.index(f'{t}_r1')))
                row[t] = judge(metric([lp[t][0]], [lp[t][1]]))
                parts[t][0].append(lp[t][0]); parts[t][1].append(lp[t][1])
            row['coarse_minus_spr'] = metric_diff([lp['coarse'][0]], [lp['coarse'][1]], [lp['spr'][0]], [lp['spr'][1]])
            row['read_miss_fraction'] = {nm: [float(zs[k]['miss'][j]) for k in (0, 1)] for j, nm in enumerate(names)}
            per[li] = row; used.append(li)
            src[li] = [str(x) for x in zs[0]['table_src']] if 'table_src' in zs[0].files else None
        pooled = None
        if used:
            pooled = {t: judge(metric(*parts[t])) for t in HO_TABLES}
            pooled['coarse_minus_spr'] = metric_diff(parts['coarse'][0], parts['coarse'][1], parts['spr'][0], parts['spr'][1])
        per_view[view] = {'roi': roi, 'lights_planned': list(HO_LIGHTS), 'lights_used': used, 'lights_missing': missing,
                          'lights_skipped': skipped, 'per_light': per, 'pooled': pooled}
    return {'state': 'RUN' if complete else 'PARTIAL', 'descriptive': True, 'rule': RULES_D['heldout_attribution'],
            'tables': {'coarse': 'WL119A C2_S (sphere level 1)', 'spr': 'WL119A C2s_S (sphere level 4)'}, 'table_sources': src,
            'per_view': per_view}


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
