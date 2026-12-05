"""WL119B (D01B) Stage C.3 / C.4: decoder-independent source-information tests on the light dictionary (dict_<OBJ>.npz of srcan_b).

  python infofloor_b.py ROOT OBJ ridge        -> C/ridge_<OBJ>.json      best linear decoders s -> F1 (operator-reconstruction floor)
  python infofloor_b.py ROOT OBJ collide      -> C/collide_<OBJ>.json    realizable collisions (LP over the dictionary)

Ridge floor (C.3): linear maps from the glass input cells of s_conv (coarse: object cells x 64 bins; white lights, one channel) to the
exact first-event field F1 (object cells x 64 bins), unconstrained and nonnegative (projected), fitted on dictionary lights 0..n-1
(n in 384 / 768 / 1536; lambda by 5-fold cross-validation on the fitting lights only; fit targets from the chain sets C / D, which
are independent of the evaluation sets), evaluated on dictionary lights 1536..2047 and on the 160 Stage C2 lights, debiased with two
independent F1 chain sets (FA, FB) and with the input noise of s_conv handled by fitting on sA and evaluating on sB. Also reported:
the same family-transfer evaluation on E1-type incident fields (C.7 f2 file, if present), and the numerical rank and singular values
of S. The nonneg variant subtracts the unconstrained decoders' target-noise term ((P_C - P_D) / 2, taken before the projection), which
over-corrects where the projection clips (descriptive only: the decisions use the unconstrained floor).

Collision LP (C.4): nonnegative mixtures a, b of dictionary lights with Phi . a = Phi . b = 1 (incident flux on the object) and
|S^T(a - b)| <= eps_LP * S^T(a + b) / 2 + eps_abs on every glass input cell (eps_abs = 1e-4 x the mean of S over the active input
cells), maximising g . F1 (a - b) for g = each object patch's exitance ('patch') and each of the 16 brightest output cells ('cell').
eps levels (the verification levels of analyzeC_b.collisions, recorded as eps_levels): numerical floor 1e-6, s_conv replica noise,
s16-recipe precision = the spread of the s16 recipe over its realisations (srcan_b's eps16_spread in dict_<OBJ>.npz: the mean over
the 160 C2 lights of the S-weighted mean relative |s16_r - s_conv mean| over r1..r3; fallback, labelled in eps16_source: the
dictionary's single s16 realisation vs s_conv). Each LP is solved at the tightened eps_LP = eps / 2 (recorded as eps_lp_levels), so
that the cells it binds keep a margin against the dictionary noise when the collision is verified at the full eps with eps_abs
granted.
Support (SUPPORT_RULE): <= 8 lights per side with centres >= 0.4 m apart within each side; a light may appear on both sides. The
dense LP (whole dictionary; HiGHS interior point with crossover, a vertex solution) is pruned per side (greedy: the largest weights
whose centres are >= 0.4 m from every light already kept) and re-solved on the union of the two pruned sets with both sides free
(HiGHS). A union solution that breaks the cap on a side is re-solved with side-specific candidate sets (a over prune(a_union), b over
prune(b_union)); if that LP is infeasible the result gets status 'support_cap_violated' and is never a candidate. Every status-0
result satisfies the cap (recorded in 'support': resolve 'union' / 'side_specific', lights per side, shared lights, minimum centre
separations; for a side-specific re-solve also the union solution it replaced). The collision clause therefore covers mixtures of
<= 8 + 8 dictionary lights only.
Candidates (CANDIDATE_RULE): for an information-preserving nonnegative linear response F = T s (T >= 0) and a nonnegative functional
g, |g.F(a - b)| / (g.F(a + b) / 2) <= max_i |s_a,i - s_b,i| / ((s_a,i + s_b,i) / 2) (plus the propagated absolute slack), i.e. <=
eps_LP + eps_abs x sum(h) / h . level (h = T^T g, level = S^T (a + b) / 2) for an LP solution: linear propagation alone produces
relative differences up to that bound, without any information loss. An LP result is a candidate iff status 0 and
|functional_rel_diff| (the pruned, support-capped LP) >= eps_LP + fmin(kind) (fmin 0.10 for 'cell', 0.05 for 'patch'). The
absolute-slack term depends on the unknown T and is not added to the thresholds; it is small for a functional fed by well-lit input
cells but can be material for a dim functional fed mainly by input cells that are nearly dark for both mixtures, so every status-0
result also records the descriptive g_level_quantile: the share of lit dictionary lights whose per-unit-flux functional value
g.F1_l / Phi_l is <= the pair's mean g.F1 (a + b) / 2 (both sides carry unit flux); a low value flags such a dim functional. Every
result records eps_value (the verification eps), eps_lp, fmin, lp_bound (= eps_LP, the propagation bound used), lp_threshold
(= eps_LP + fmin), lp_margin (= |rel| - eps_LP - fmin), lp_margin_norm (= lp_margin / fmin), lp_candidate, lp_verification_threshold
(= eps + fmin, the threshold analyzeC_b verifies against) and lp_reaches_verification_threshold (|rel| >= eps + fmin); margins are
None and both flags False without a status-0 result. A candidate in the band eps_LP + fmin <= |rel| < eps + fmin is listed, but its
LP excess alone does not reach the verification threshold: it verifies only if its in-room |rel| exceeds the LP value (analyzeC_b
LEVEL_STATES_RULE gives a level whose measured candidates all lie in the band its own, open state).
Per eps level (collide_levels) the candidates are ranked by the margin to the verification threshold (|rel| - eps - fmin) / fmin (the
same order as lp_margin_norm within a kind; across kinds every candidate whose LP excess reaches eps + fmin precedes every in-band
one; ties: kind, index) and the first COLLIDE_CAP[obj]
(sphere 4, lens 2) are written to top_<eps>, every entry of which plan_b's Cver stage measures in-room; levels[<eps>] records
n_LP_ok, n_candidates, n_lp_band (candidates in the band), n_lp_reaching_verification_threshold, n_measured (= min(n_candidates,
cap)), cap_truncated, the dense and pruned |rel| maxima and dense_material_dropped: the dense LP results whose |rel| reaches
eps_LP + fmin while the pruned / support-capped result is not a candidate (count, max, reason). analyzeC_b.collisions re-derives the
same lists from the stored results and refuses a collide file whose format is not COLLIDE_FORMAT. colv_mismatch is the one check
(stageC_b colverify, analyzeC_b collisions) that an in-room measurement file colv_<obj>_<idx>_<side>.npz belongs to the listed result's
side (the same lights and weights): a file of an earlier collide file is refused as stale."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402

NB = C.NB

# ------------------------------------------------------------------------------------------------ collision LP rules (C.4)
COLLIDE_EA_FRAC = 1e-4
COLLIDE_LP_EPS_FACTOR = 0.5   # each LP is solved at eps_LP = eps / 2; analyzeC_b verifies at the full eps (with eps_abs granted)
COLLIDE_WORKERS = 7           # two collide jobs run side by side in the Cpost stage (16 cores)
COLLIDE_EPS_LEVELS = ('numerical', 's_conv_noise', 's16_precision')
COLLIDE_FMIN = {'cell': 0.10, 'patch': 0.05}           # materiality per functional kind (analyzeC_b RULES functional_min / patch_exitance_min)
COLLIDE_CAP = {'sph': 4, 'lens': 2}                    # candidates listed in top_<eps> (and measured in-room) per eps level
COLLIDE_SUPPORT = {'max_lights': 8, 'min_sep_m': 0.4}  # per side
COLLIDE_FORMAT = 'infofloor_b collide v2 (propagation-bound candidates C-01 / C-02, support cap C-05)'
CANDIDATE_RULE = ('an LP result is a collision candidate iff its pruned, support-capped LP solved (status 0) and |functional_rel_diff| >= '
                  'eps_LP + fmin(kind) (eps_LP = the LP level = eps / 2; fmin = 0.10 for a cell functional, 0.05 for a patch exitance): '
                  'an information-preserving nonnegative linear response F = T s (T >= 0) with a nonnegative functional g gives '
                  '|g.F(a - b)| / (g.F(a + b) / 2) <= max_i |s_a,i - s_b,i| / ((s_a,i + s_b,i) / 2) (plus the propagated absolute slack), '
                  'i.e. <= eps_LP + eps_abs x sum(h) / h.level (h = T^T g) for an LP solution, so only a material excess fmin over the '
                  'propagation bound eps_LP can indicate information loss (the absolute-slack term depends on the unknown T and is not '
                  'added; it can be material for a dim functional, flagged descriptively by g_level_quantile); per eps level the candidates are '
                  'ranked by (|rel| - eps - fmin) / fmin, the margin to the verification threshold (the same order as (|rel| - eps_LP - '
                  'fmin) / fmin within a kind; across kinds every candidate whose LP excess reaches eps + fmin precedes every in-band one; '
                  'ties: kind, index) and the first COLLIDE_CAP (sphere 4, lens 2) are listed '
                  'in top_<eps> and measured in-room; every result records lp_verification_threshold = eps + fmin (the threshold of the '
                  'in-room verification) and lp_reaches_verification_threshold = |rel| >= eps + fmin: a candidate in the band eps_LP + '
                  'fmin <= |rel| < eps + fmin is listed but verifies only if its in-room |rel| exceeds the LP value; n_LP_ok, '
                  'n_candidates, n_lp_band (candidates in that band), n_lp_reaching_verification_threshold, n_measured = '
                  'min(n_candidates, cap) and cap_truncated are recorded, and dense LP results that reach eps_LP + fmin while the pruned / '
                  'support-capped result does not are recorded as dense_material_dropped (count, max)')
SUPPORT_RULE = ('<= 8 lights per side with centres >= 0.4 m apart within each side (a light may appear on both sides): the dense LP over '
                'the whole dictionary is pruned per side (greedy, largest weights first, centres >= 0.4 m from every kept light) and '
                're-solved on the union of the two pruned sets with both sides free; a union solution that breaks the cap on a side is '
                're-solved with side-specific candidate sets (a over prune(a_union), b over prune(b_union)); if that LP is infeasible the '
                "result has status 'support_cap_violated' and is never a candidate")


def jdump(x, fn):
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1)); os.replace(tmp, fn)


def _pooled(num, den, nump, denp):
    per = np.sqrt(np.maximum(num, 0) / np.maximum(den, 1e-300))
    rng = np.random.default_rng(0); bs = []
    for _ in range(400):
        j = rng.integers(0, len(num), len(num)); bs.append(math.sqrt(max(num[j].sum(), 0) / max(den[j].sum(), 1e-300)))
    return {'bin': math.sqrt(max(num.sum(), 0) / den.sum()), 'bin_ci95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            'patch': math.sqrt(max(nump.sum(), 0) / denp.sum()), 'bin_q90': float(np.quantile(per, 0.9)), 'n': int(len(num))}


def debiased(PA, PB, FA, FB, noise=None):
    """Pooled debiased relative RMS (bin and patch level, bootstrap-over-lights CI, per-light q90) of predictors PA / PB (PA = PB for a
    single predictor) against two independent target sets FA / FB. noise = (NA, NB): the target-noise component the decoder carries
    (estimated from decoders fitted on independent targets, see fit_pair); its expected product is subtracted (the 'bin' value is
    noise-corrected; 'bin_raw' is not). For the projected (nonneg) predictor job_ridge passes the unconstrained decoders' noise term,
    which over-subtracts where the projection clips (descriptive variant only)."""
    num = ((PA - FA) * (PB - FB)).sum(1); den = (FA * FB).sum(1)
    Pa, Pb, Ap, Bp = [x.reshape(len(x), -1, NB).sum(2) for x in (PA, PB, FA, FB)]
    nump = ((Pa - Ap) * (Pb - Bp)).sum(1); denp = (Ap * Bp).sum(1)
    raw = _pooled(num, den, nump, denp)
    if noise is None:
        return dict(raw, bin_raw=raw['bin'], noise_corrected=False)
    NA, NB_ = noise
    cn = (NA * NB_).sum(1); cnp = (NA.reshape(len(NA), -1, NB).sum(2) * NB_.reshape(len(NB_), -1, NB).sum(2)).sum(1)
    cor = _pooled(num - cn, den, nump - cnp, denp)
    return dict(cor, bin_raw=raw['bin'], patch_raw=raw['patch'], noise_corrected=True,
                decoder_target_noise_share=float(cn.sum() / max(num.sum(), 1e-300)))


def fit_pair(X, YC, YD, lam):
    """Ridge decoders fitted on the two independent target sets C and D (the decoder on their mean is (W_C + W_D) / 2, ridge being
    linear in the targets)."""
    return ridge_fit(X, YC, lam), ridge_fit(X, YD, lam)


def predict(S, WC, WD):
    """Prediction of the mean decoder and its target-noise component (P_C - P_D) / 2 (E[((P_C - P_D) / 2)^2] = Var(P noise))."""
    PC, PD = S @ WC, S @ WD
    return 0.5 * (PC + PD), 0.5 * (PC - PD)


def f1_mean(z):
    """Sample-weighted mean of the four chain-set estimates (sets C / D carry half the samples of A / B)."""
    return (2 * z['FA'].astype(np.float64) + 2 * z['FB'].astype(np.float64) + z['FC'].astype(np.float64) + z['FD'].astype(np.float64)) / 6.0


def ridge_fit(X, Y, lam):
    A = X.T @ X; A[np.diag_indices_from(A)] += lam
    return np.linalg.solve(A, X.T @ Y)


def cv_lambda(X, Y, grid, folds=5, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(X)); parts = np.array_split(idx, folds)
    scale = np.trace(X.T @ X) / X.shape[1]
    best = None
    for g in grid:
        lam = g * scale; err = 0.0
        for f in range(folds):
            te = parts[f]; trn = np.concatenate([parts[j] for j in range(folds) if j != f])
            W = ridge_fit(X[trn], Y[trn], lam)
            err += float(((X[te] @ W - Y[te]) ** 2).sum())
        if best is None or err < best[1]:
            best = (lam, err, g)
    return best[0], best[2]


def job_ridge(root, obj):
    fn = root / 'C' / f'ridge_{obj}.json'
    if fn.exists():
        return
    z = np.load(root / 'C' / f'dict_{obj}.npz')
    sA, sB = z['sA'].astype(np.float64), z['sB'].astype(np.float64)
    FA, FB = z['FA'].astype(np.float64), z['FB'].astype(np.float64)
    # decoder fit targets from the chain sets C / D only: every light's first-event field is estimated on the SAME chain samples (common
    # random numbers across lights), so a decoder fitted on targets containing the A / B chain noise learns that noise and the debiased
    # held-out product (P - FA)(P - FB) turns negative (a spurious 0 floor); C / D are independent of the evaluation sets A / B. The
    # C / D noise itself is common to all lights, so more training lights do not average it out: it is estimated from decoders fitted
    # on C and on D separately and its expected contribution subtracted (noise-corrected floor; the raw floor is reported beside it).
    FC, FD = z['FC'].astype(np.float64), z['FD'].astype(np.float64)
    Fm = 0.5 * (FC + FD)
    act = np.nonzero((sA + sB).max(0) > 0)[0]
    out = {'obj': obj, 'n_in_active': int(len(act)), 'n_out': int(FA.shape[1])}
    sv = np.linalg.svd(0.5 * (sA + sB)[:, act], compute_uv=False)
    out['S_singular_values'] = {'n': int(len(sv)), 'rank_1e-6': int((sv > 1e-6 * sv[0]).sum()), 'rank_1e-3': int((sv > 1e-3 * sv[0]).sum()),
                                'sv_quantiles': [float(x) for x in np.quantile(sv, [0, 0.1, 0.5, 0.9, 1.0])]}
    te = np.arange(1536, 2048)
    grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    c2s = z['c2_sB'].astype(np.float64) if 'c2_sB' in z.files else None
    c2A = z['c2_FA'].astype(np.float64) if c2s is not None else None
    c2B = z['c2_FB'].astype(np.float64) if c2s is not None else None
    curves = {}
    Wfull = None
    for n in (384, 768, 1536):
        trn = np.arange(n)
        X = sA[np.ix_(trn, act)]
        lam, g = cv_lambda(X, Fm[trn], grid)
        WC, WD = fit_pair(X, FC[trn], FD[trn], lam)
        P, N = predict(sB[np.ix_(te, act)], WC, WD)
        c2 = None
        if c2s is not None:
            P2, N2 = predict(c2s[:, act], WC, WD)
            c2 = {'unconstrained': debiased(P2, P2, c2A, c2B, (N2, N2)),
                  'nonneg': debiased(np.maximum(P2, 0), np.maximum(P2, 0), c2A, c2B, (N2, N2))}
        curves[n] = {'lambda_grid_factor': g,
                     'heldout_dictionary': {'unconstrained': debiased(P, P, FA[te], FB[te], (N, N)),
                                            'nonneg': debiased(np.maximum(P, 0), np.maximum(P, 0), FA[te], FB[te], (N, N))},
                     'c2_lights': c2}
        if n == 1536:
            Wfull = (WC, WD)
    out['learning_curve'] = curves
    trn = np.arange(1536)
    WC, WD = Wfull
    f2 = root / 'C' / f'f2family_{obj}.npz'
    if f2.exists():
        # family transfer: the decoder fitted on direct-light fields applied to room-reflected (E1-type) incident fields of the C.7 ladder
        # (Ebar_s: the same cell-integrated, true-measure quantity as s), target the exact NEE-scope single flight F2 (sets A / B, red
        # channel); the two gather replicas give independent inputs; the decoder's own target noise is corrected as above
        zf = np.load(f2)
        E0, E1_ = zf['Ebar_s0'].astype(np.float64), zf['Ebar_s1'].astype(np.float64)
        PA, NA = predict(E0[:, act], WC, WD)
        PB, NB_ = predict(E1_[:, act], WC, WD)
        F2A, F2B = zf['F2A'].astype(np.float64), zf['F2B'].astype(np.float64)
        inact = np.setdiff1d(np.arange(E0.shape[1]), act)
        out['family_transfer_E1_fields'] = {'unconstrained': debiased(PA, PB, F2A, F2B, (NA, NB_)),
                                            'nonneg': debiased(np.maximum(PA, 0), np.maximum(PB, 0), F2A, F2B, (NA, NB_)),
                                            'E1_energy_share_in_inputs_never_lit_by_dictionary': float((E0[:, inact].sum() + E1_[:, inact].sum()) /
                                                                                                         max(E0.sum() + E1_.sum(), 1e-300)),
                                            'lights': 'C2 held-out 128-159 + the fixture light'}
    # C.6 locality floor: the best per-patch linear map (inputs of patch i -> outputs of patch i only), same fit / evaluation protocol
    npatch = FA.shape[1] // NB
    lam_loc = []
    P_te = np.zeros((len(te), FA.shape[1])); N_te = np.zeros_like(P_te)
    P_c2 = np.zeros((len(c2s), FA.shape[1])) if c2s is not None else None
    N_c2 = np.zeros_like(P_c2) if c2s is not None else None
    for i in range(npatch):
        cols = np.arange(i * NB, (i + 1) * NB)
        ai = np.intersect1d(cols, act)
        if len(ai) == 0:
            continue
        Xi = sA[np.ix_(trn, ai)]
        lam_i, g_i = cv_lambda(Xi, Fm[np.ix_(trn, cols)], grid)
        WiC, WiD = fit_pair(Xi, FC[np.ix_(trn, cols)], FD[np.ix_(trn, cols)], lam_i)
        lam_loc.append(g_i)
        P_te[:, cols], N_te[:, cols] = predict(sB[np.ix_(te, ai)], WiC, WiD)
        if P_c2 is not None:
            P_c2[:, cols], N_c2[:, cols] = predict(c2s[:, ai], WiC, WiD)
    out['locality_floor'] = {'heldout_dictionary': debiased(P_te, P_te, FA[te], FB[te], (N_te, N_te)),
                             'c2_lights': (debiased(P_c2, P_c2, c2A, c2B, (N_c2, N_c2)) if P_c2 is not None else None),
                             'lambda_grid_factors': lam_loc,
                             'rule': 'necessity evidence for a nonlocal glass response iff the held-out dictionary bin-level lower 95 % bound > 0.10'}
    out['locality_necessity'] = bool(out['locality_floor']['heldout_dictionary']['bin_ci95'][0] > 0.10)
    out['floor_at_1536'] = curves[1536]['heldout_dictionary']
    jdump(out, fn)


# ------------------------------------------------------------------------------------------------ collision LP (C.4)
_CG = {}


def _collide_init(path):
    """Process-pool initializer: the dictionary matrices of job_collide, loaded once per worker."""
    z = np.load(path)
    S = 0.5 * (z['sA'] + z['sB']).astype(np.float64)
    F = f1_mean(z)
    act = np.nonzero(S.max(0) > 0)[0]
    _CG.update(S=S, F=F, pos=z['pos'].astype(np.float64), K=len(S), act=act, Sa=S[:, act], flux=S.sum(1),
               omc=np.tile(z['om'].astype(np.float64), F.shape[1] // NB))


def _collide_solve(cand_a, cand_b, eps, g, method):
    """LP over the candidate lights cand_a of side a and cand_b of side b (pass the same array for a joint candidate set): maximise
    g . F1 (a - b) subject to |S^T (a - b)| <= eps S^T (a + b) / 2 + eps_abs on every active input cell, Phi . a = Phi . b = 1 and
    a, b >= 0. Returns the scipy result and g . F1 per light of cand_a."""
    from scipy.optimize import linprog
    Sa, flux, F = _CG['Sa'], _CG['flux'], _CG['F']
    same = cand_b is cand_a
    SA = Sa[cand_a]; SB = SA if same else Sa[cand_b]
    ka, kb = len(cand_a), len(cand_b)
    ea = COLLIDE_EA_FRAC * Sa.mean()
    A1 = np.hstack([SA.T * (1 - eps / 2), -SB.T * (1 + eps / 2)])
    A2 = np.hstack([-SA.T * (1 + eps / 2), SB.T * (1 - eps / 2)])
    Aeq = np.vstack([np.concatenate([flux[cand_a], np.zeros(kb)]), np.concatenate([np.zeros(ka), flux[cand_b]])])
    gva = F[cand_a] @ g
    gvb = gva if same else F[cand_b] @ g
    r = linprog(-np.concatenate([gva, -gvb]), A_ub=np.vstack([A1, A2]), b_ub=np.full(2 * SA.shape[1], ea), A_eq=Aeq, b_eq=np.ones(2),
                bounds=(0, None), method=method)
    return r, gva


def _collide_prune(w, cap=COLLIDE_SUPPORT['max_lights'], sep=COLLIDE_SUPPORT['min_sep_m']):
    """<= cap lights of largest weight whose centres are >= sep apart (w over the whole dictionary)."""
    pos = _CG['pos']
    keep = []
    for j in np.argsort(-w):
        if w[j] <= 1e-9 * w.max():
            break
        if all(np.linalg.norm(pos[j] - pos[q]) >= sep for q in keep):
            keep.append(int(j))
        if len(keep) >= cap:
            break
    return np.array(keep, np.int64)


def _side_support(w):
    """Support of one side as stored and measured (lights with weight > 0): number of lights and the minimum centre separation in m
    (None below two lights)."""
    j = np.nonzero(w > 0)[0]
    if len(j) < 2:
        return int(len(j)), None
    p = _CG['pos'][j]
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    return int(len(j)), float(d[np.triu_indices(len(j), 1)].min())


def _support_ok(w):
    n, sep = _side_support(w)
    return n <= COLLIDE_SUPPORT['max_lights'] and (sep is None or sep >= COLLIDE_SUPPORT['min_sep_m'])


def _support_info(a, b):
    na, sa = _side_support(a); nb, sb = _side_support(b)
    return {'n_a': na, 'n_b': nb, 'n_shared': int(((a > 0) & (b > 0)).sum()), 'min_sep_a_m': sa, 'min_sep_b_m': sb}


def _rel(g, a, b):
    """Relative functional difference (g.F1 a - g.F1 b) / ((g.F1 a + g.F1 b) / 2) of two mixtures over the whole dictionary."""
    F = _CG['F']
    ga, gb = g @ (F.T @ a), g @ (F.T @ b)
    return float((ga - gb) / max(0.5 * (ga + gb), 1e-300))


def lp_fields(rel, kind, eps, eps_lp):
    """Propagation-bound fields of one LP result (CANDIDATE_RULE): rel = its pruned, support-capped relative functional difference
    (None without a status-0 result), kind 'cell' / 'patch', eps = the verification level, eps_lp = the LP level. lp_candidate: |rel| >=
    eps_lp + fmin (listed); lp_reaches_verification_threshold: |rel| >= eps + fmin (the LP excess alone reaches the threshold analyzeC_b
    verifies against; a candidate below it lies in the band eps_lp + fmin <= |rel| < eps + fmin)."""
    fmin = COLLIDE_FMIN[kind]
    thr = eps_lp + fmin
    vthr = eps + fmin
    m = None if rel is None else abs(rel) - thr
    return {'eps_value': float(eps), 'eps_lp': float(eps_lp), 'fmin': fmin, 'lp_bound': float(eps_lp), 'lp_threshold': float(thr),
            'lp_margin': (None if m is None else float(m)), 'lp_margin_norm': (None if m is None else float(m / fmin)),
            'lp_candidate': bool(m is not None and m >= 0), 'lp_verification_threshold': float(vthr),
            'lp_reaches_verification_threshold': bool(rel is not None and abs(rel) - vthr >= 0)}


def colv_mismatch(ids, w, side):
    """Why an in-room measurement file colv_<obj>_<idx>_<side>.npz (its 'ids' and 'w'; None if absent) does not belong to the side
    `side` ({light: weight}, the listed collide result's 'a' or 'b'), or None if it does: the same lights (sorted ids) with the same
    weights (rtol 1e-6). stageC_b.job_colverify and analyzeC_b.collisions refuse a mismatch (a stale measurement of an earlier collide
    file: the result index keeps its task meaning while the support-capped LP may change its lights or weights)."""
    want = sorted(int(k) for k in side)
    if ids is None or w is None:
        return f'no light ids / weights recorded (listed lights {want})'
    got = [int(j) for j in np.asarray(ids).ravel()]
    if got != want:
        return f'lights {got} differ from the listed lights {want}'
    wmap = {int(k): float(v) for k, v in side.items()}
    wv = np.asarray(w, np.float64).ravel()
    exp = [wmap[j] for j in got]
    if len(wv) != len(exp) or not np.allclose(wv, exp, rtol=1e-6, atol=0.0):
        return f'weights {wv.tolist()} differ from the listed weights {exp} (lights {got})'
    return None


def _dense_rel(r):
    """The dense LP's relative functional difference of a stored result (None if the dense LP failed)."""
    return r.get('dense_functional_rel_diff', r.get('dense_rel_diff'))


def _collide_task(task):
    en, eps, kind, ix = task
    S, F, K, act, Sa, omc = _CG['S'], _CG['F'], _CG['K'], _CG['act'], _CG['Sa'], _CG['omc']
    eps_lp = COLLIDE_LP_EPS_FACTOR * eps                              # tightened LP level; verification uses the full eps
    g = np.zeros(F.shape[1])
    if kind == 'patch':
        g[ix * NB:(ix + 1) * NB] = omc[ix * NB:(ix + 1) * NB]
    else:
        g[ix] = 1.0
    out = {'eps': en, 'eps_lp': eps_lp, 'kind': kind, 'index': ix}
    out.update(lp_fields(None, kind, eps, eps_lp))
    allk = np.arange(K)
    r, gv = _collide_solve(allk, allk, eps_lp, g, 'highs-ipm')        # dense LP: interior point with crossover (vertex solution)
    if r.status != 0:
        out['status'] = int(r.status)
        return out
    a, b = r.x[:K], r.x[K:]
    dense = float((gv @ a - gv @ b) / max(0.5 * (gv @ a + gv @ b), 1e-300))
    out['dense_functional_rel_diff'] = dense
    # support cap: keep <= 8 well-separated lights per side, re-solve on the union of the two pruned sets (both sides free)
    cand2 = np.unique(np.concatenate([_collide_prune(a), _collide_prune(b)]))
    r2, _ = _collide_solve(cand2, cand2, eps_lp, g, 'highs')
    if r2.status != 0:
        out.update(status='pruned_infeasible', dense_rel_diff=dense)
        return out
    a2 = np.zeros(K); b2 = np.zeros(K); a2[cand2] = r2.x[:len(cand2)]; b2[cand2] = r2.x[len(cand2):]
    resolve, union = 'union', None
    if not (_support_ok(a2) and _support_ok(b2)):
        # the union solution breaks the cap on a side (more than 8 lights, or centres closer than 0.4 m): re-solve with side-specific
        # candidate sets, a over prune(a_union) and b over prune(b_union)
        union = dict(_support_info(a2, b2), functional_rel_diff=_rel(g, a2, b2))
        ca, cb = _collide_prune(a2), _collide_prune(b2)
        r3, _ = _collide_solve(ca, cb, eps_lp, g, 'highs')
        a2 = np.zeros(K); b2 = np.zeros(K)
        if r3.status == 0:
            a2[ca] = r3.x[:len(ca)]; b2[cb] = r3.x[len(ca):]
        if r3.status != 0 or not (_support_ok(a2) and _support_ok(b2)):
            out.update(status='support_cap_violated', union=union, side_specific_lp_status=int(r3.status))
            return out
        resolve = 'side_specific'
    sa, sb = S.T @ a2, S.T @ b2; fa, fb = F.T @ a2, F.T @ b2
    ga, gb = g @ fa, g @ fb
    rel = float((ga - gb) / max(0.5 * (ga + gb), 1e-300))
    lit = _CG['flux'] > 0
    per_flux = gv[lit] / _CG['flux'][lit]                             # g.F1 per unit incident flux of every lit dictionary light
    out.update({'status': 0, 'functional_rel_diff': rel,
                'g_level_quantile': float((per_flux <= 0.5 * (ga + gb)).mean()) if len(per_flux) else None,
                'field_bin_rel_l1': float(np.abs(fa - fb).sum() / max(0.5 * (fa + fb).sum(), 1e-300)),
                'field_patch_rel_l1': float(np.abs((fa - fb).reshape(-1, NB).sum(1)).sum() / max(0.5 * (fa + fb).sum(), 1e-300)),
                's_rel_l1': float(np.abs(sa - sb).sum() / max(0.5 * (sa + sb).sum(), 1e-300)),
                's_max_cell_rel': float(np.max(np.abs(sa - sb)[act] / np.maximum(0.5 * (sa + sb)[act], 1e-30 + COLLIDE_EA_FRAC * Sa.mean()))),
                'support': dict(_support_info(a2, b2), resolve=resolve, union=union),
                'a': {int(j): float(a2[j]) for j in np.nonzero(a2 > 0)[0]}, 'b': {int(j): float(b2[j]) for j in np.nonzero(b2 > 0)[0]}})
    out.update(lp_fields(rel, kind, eps, eps_lp))
    return out


def collide_levels(res, obj):
    """Per eps level of a collide result set (CANDIDATE_RULE; a pure function of res['eps_levels'], res['eps_lp_levels'] and
    res['results'], so job_collide writes it and analyzeC_b.collisions re-derives it): the LP candidates ranked by the margin to the
    verification threshold (|rel| - eps - fmin) / fmin (ties: kind, index), the listed subset top_result_idx (the first COLLIDE_CAP[obj]), the counts n_results / n_dense_failed /
    n_pruned_infeasible / n_support_cap_violated / n_support_side_specific / n_LP_ok / n_candidates / n_lp_band (candidates in the band
    eps_LP + fmin <= |rel| < eps + fmin, listed or not) / n_lp_reaching_verification_threshold (|rel| >= eps + fmin) / n_measured
    (= min(n_candidates, cap)) / cap_truncated, the dense and pruned |rel| maxima, and dense_material_dropped (dense |rel| >= eps_LP +
    fmin while the pruned / support-capped result is not a candidate: count, max, by reason, the 16 largest)."""
    cap = COLLIDE_CAP[obj]
    R = res['results']
    out = {}
    for en, eps in res['eps_levels'].items():
        eps = float(eps); eps_lp = float(res['eps_lp_levels'][en])
        idx = [i for i, r in enumerate(R) if r.get('eps') == en]
        ok = [i for i in idx if R[i].get('status') == 0]
        cands = []
        n_band = 0
        for i in ok:
            f = lp_fields(R[i]['functional_rel_diff'], R[i]['kind'], eps, eps_lp)
            if f['lp_candidate']:
                cands.append(((abs(R[i]['functional_rel_diff']) - f['lp_verification_threshold']) / f['fmin'], R[i]['kind'], R[i]['index'], i))
                n_band += int(not f['lp_reaches_verification_threshold'])
        cands.sort(key=lambda t: (-t[0], t[1], t[2]))
        top = [t[3] for t in cands[:cap]]
        dropped = []
        for i in idx:
            r = R[i]
            d = _dense_rel(r)
            if d is None or not lp_fields(d, r['kind'], eps, eps_lp)['lp_candidate']:
                continue
            kept = r.get('status') == 0 and lp_fields(r['functional_rel_diff'], r['kind'], eps, eps_lp)['lp_candidate']
            if kept:
                continue
            dropped.append({'result_idx': i, 'kind': r['kind'], 'index': r['index'], 'dense_rel': float(abs(d)),
                            'pruned_rel': (float(abs(r['functional_rel_diff'])) if r.get('status') == 0 else None),
                            'reason': ('pruned LP below eps_LP + fmin' if r.get('status') == 0 else str(r.get('status')))})
        dropped.sort(key=lambda x: (-x['dense_rel'], x['kind'], x['index']))
        reasons = {}
        for x in dropped:
            reasons[x['reason']] = reasons.get(x['reason'], 0) + 1
        dens = [abs(d) for d in (_dense_rel(R[i]) for i in idx) if d is not None]
        prun = [abs(R[i]['functional_rel_diff']) for i in ok]
        st = [R[i].get('status') for i in idx]
        out[en] = {'eps': eps, 'eps_lp': eps_lp, 'cap': cap, 'n_results': len(idx),
                   'n_dense_failed': sum(1 for s in st if not isinstance(s, str) and s != 0),
                   'n_pruned_infeasible': st.count('pruned_infeasible'), 'n_support_cap_violated': st.count('support_cap_violated'),
                   'n_support_side_specific': sum(1 for i in ok if (R[i].get('support') or {}).get('resolve') == 'side_specific'),
                   'n_LP_ok': len(ok), 'n_candidates': len(cands), 'n_lp_band': n_band, 'n_lp_reaching_verification_threshold': len(cands) - n_band,
                   'n_measured': min(len(cands), cap), 'cap_truncated': len(cands) > cap,
                   'top_result_idx': top,
                   'top': [dict({'result_idx': i, 'kind': R[i]['kind'], 'index': R[i]['index'], 'lp_functional_rel_diff': R[i]['functional_rel_diff']},
                                **{k: v for k, v in lp_fields(R[i]['functional_rel_diff'], R[i]['kind'], eps, eps_lp).items()
                                   if k in ('lp_margin_norm', 'lp_reaches_verification_threshold')}) for i in top],
                   'dense_rel_max': (float(max(dens)) if dens else None), 'pruned_rel_max': (float(max(prun)) if prun else None),
                   'dense_material_dropped': {'n': len(dropped), 'max_dense_rel': (dropped[0]['dense_rel'] if dropped else None),
                                              'by_reason': reasons, 'largest': dropped[:16],
                                              'rule': 'dense LP |rel| >= eps_LP + fmin(kind) while the pruned / support-capped result is not a candidate'}}
    return out


def job_collide(root, obj):
    from concurrent.futures import ProcessPoolExecutor
    fn = root / 'C' / f'collide_{obj}.json'
    if fn.exists():
        return
    cap = COLLIDE_CAP[obj]                                            # a declared verification cap per object (KeyError otherwise)
    path = root / 'C' / f'dict_{obj}.npz'
    _collide_init(path)
    z = np.load(path)
    S, F, K = _CG['S'], _CG['F'], _CG['K']
    npatch = F.shape[1] // NB
    # eps levels (verification levels; the LPs are solved at eps_LP = COLLIDE_LP_EPS_FACTOR x eps): per-cell relative noise of one
    # s_conv replica, and the s16-recipe precision = the spread of the s16 recipe over its realisations (srcan_b eps16_spread; fallback,
    # labelled: the dictionary's single s16 realisation vs s_conv)
    rel_conv = np.abs(z['sA'] - z['sB']).astype(np.float64) / np.maximum(S, 1e-30)
    rel16 = np.abs(z['s16'].astype(np.float64) - S) / np.maximum(S, 1e-30)
    wts = S / np.maximum(S.sum(1, keepdims=True), 1e-30)
    eps_conv = float((rel_conv * wts).sum(1).mean()); eps16_single = float((rel16 * wts).sum(1).mean())
    if 'eps16_spread' in z.files:
        eps16 = float(z['eps16_spread'])
        src16 = 'spread of the s16 recipe over its realisations r1..r3 (srcan_b eps16_spread: 160 C2 lights, S-weighted mean relative |s16_r - s_conv mean|)'
    else:
        eps16 = eps16_single
        src16 = 'FALLBACK: single dictionary s16 realisation vs s_conv (dict_<OBJ>.npz carries no eps16_spread)'
    eps_levels = {'numerical': 1e-6, 's_conv_noise': eps_conv, 's16_precision': eps16}
    assert tuple(eps_levels) == COLLIDE_EPS_LEVELS
    eps_lp_levels = {en: COLLIDE_LP_EPS_FACTOR * e for en, e in eps_levels.items()}
    funcs = [('patch', i) for i in range(npatch)] + [('cell', int(j)) for j in np.argsort(-(F.mean(0)))[:16]]
    tasks = [(en, eps, kind, ix) for en, eps in eps_levels.items() for kind, ix in funcs]
    with ProcessPoolExecutor(max_workers=COLLIDE_WORKERS, initializer=_collide_init, initargs=(path,)) as ex:
        results = list(ex.map(_collide_task, tasks))
    res = {'format': COLLIDE_FORMAT, 'obj': obj, 'K': K, 'n_in_active': int(len(_CG['act'])), 'eps_levels': eps_levels,
           'eps_lp_levels': eps_lp_levels, 'eps_lp_factor': COLLIDE_LP_EPS_FACTOR, 'eps_abs': float(COLLIDE_EA_FRAC * _CG['Sa'].mean()),
           'eps_abs_frac': COLLIDE_EA_FRAC, 'eps16_source': src16, 'eps16_single_dictionary_realisation': eps16_single,
           'fmin': dict(COLLIDE_FMIN), 'cap': cap, 'support': dict(COLLIDE_SUPPORT), 'candidate_rule': CANDIDATE_RULE,
           'support_rule': SUPPORT_RULE, 'results': results,
           'solver': 'HiGHS interior point with crossover (dense LP), HiGHS (pruned LPs: union and side-specific re-solve)'}
    res['levels'] = collide_levels(res, obj)
    for en in eps_levels:
        # the listed candidates are the stored result dicts themselves (plan_b / analyzeC_b locate them with results.index)
        res[f'top_{en}'] = [results[i] for i in res['levels'][en]['top_result_idx']]
    jdump(res, fn)


if __name__ == '__main__':
    root, obj, job = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    t0 = time.perf_counter()
    {'ridge': job_ridge, 'collide': job_collide}[job](root, obj)
    print(json.dumps({'job': job, 'obj': obj, 's': round(time.perf_counter() - t0, 1)}), flush=True)
