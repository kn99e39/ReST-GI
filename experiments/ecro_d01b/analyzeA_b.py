"""WL119B (D01B) Stage A analysis: ownership and interface contract of the complete estimator (CPU, process pool over fixture-views).
  python analyzeA_b.py ROOT     -> ROOT/A/stageA.json
Frozen rules: protocol/d01b.json stage_A. Per fixture-view (FV) and ROI, with launch-jackknife SEs (camera) and pass-jackknife SEs
(references): WL119A integrity (WL119A FVs), accounting identities per rule / family / family x rule, Q vs P, path vs ptracer,
reference noise, LOW / HIGH shares, the HIGH radiance and HIGH address classes per rule, families, TIR; null invariance (M vs N, LZ_M
vs N) per rule; IOR continuity (N, M, S105, S; descriptive); lens materiality gates (change metric with a launch-jackknife SE over the
per-launch R1 HIGH block sums of the four renders on blocks entirely inside the ROI, block bootstrap secondary / fallback below 20 full
blocks); LOW burden per rule (deploy replicas; block statistics on the full blocks that carry LOW signal; one replica resample per
bootstrap iteration shared by all rules, so the economic ratio to R1 is paired); null interface audit (stageA_b.null_audit). Scope: B
vs Bcov is not re-run for new fixture-views (WL119A measured B coverage); the 'scope' key of stageA.json says so.

ROI applicability (fv_metrics; a skipped ROI is listed with its reason in the FV's 'rois_skipped' (names in summary.rois_skipped) and
takes no part in Q_qualified / references_qualified, the address rows or any other fv_metrics row; the LOW-burden rows (low_burden) are
computed from the deploy replicas for every ROI with >= 64 source pixels, and an ROI without LOW signal there has no_signal True with
None statistics and no economic flag):
  * fewer than TOL['roi_min_pix'] (64) pixels in the ROI source's mask (unchanged rule);
  * class-map criterion: an ROI taken from another fixture's class map (common_b.ROI_SOURCE, e.g. LZ_P uses LZ's masks; N's 'LZ:'
    ROIs) is intersected with the pixels that are not occluder / plate / miss (cls != -1) in the fixture-view's OWN class map
    (A/masks_<fix>_<cam>.npz); the counts before / after are recorded ('npix_roi_source', 'npix'); an ROI with fewer than 64 such
    pixels has no signal in this fixture (e.g. LZ_P_VTL floor_far: all 2,630 pixels are the black plate) and is skipped. ROI means
    (Q, references, HIGH radiance) are normalised by 'npix' (the visible pixels). The per-launch camera sums exist only for the ROI
    source's pixel set, so Q and the references are both summed over that set: the excluded pixels are black at their centres (the
    reflectance-0 non-emitting plate, or a miss) and add only footprint-edge light, identically to Q and to the references, so the
    Q-vs-reference comparison and every share are unchanged by the intersection;
  * an ROI whose path-reference mean and Q mean are both exactly 0 is skipped ('P = Q = 0 (no signal in this fixture)').
Reference qualification: the light tracer (ptracer) is structurally NA (camera sees a delta dielectric surface first) on the ROIs
object / through_focal / through_annulus of smooth-dielectric fixtures only (object kind in common_b.SMOOTH_DIEL: diel, match,
diel105; WL119A's (fixture, ROI) rule extended to the new smooth fixtures); there, and where no ptracer reference exists, the
reference is qualified by Q (independent implementation); elsewhere (rough, opaque, empty-room objects with a ptracer reference) by
path / ptracer agreement. The class-3 share of HIGH is undefined (NaN; addr_consistent None) when the ROI's HIGH radiance is 0."""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import stats_b as SB  # noqa: E402

RULES = ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')
NRULE = len(RULES)
FAMS = ('F0_none', 'F1_ext_refl', 'F2_simple_trans', 'F3p_int_refl', 'F3t_tir', 'F4_reentry', 'F4c_controlled_reentry', 'F5_rough')
FAMRULES = ('R1', 'R1n', 'RdtT', 'RdtA')
B_TOTAL, B_EMITVIS, B_RULE = 0, 1, 2
B_ADDR = B_RULE + NRULE * 6
B_BCOV = B_ADDR + NRULE * 3
B_DMED = B_BCOV + 3
B_FAM = B_DMED + 3
B_FAMRULE = B_FAM + len(FAMS)
B_TIR = B_FAMRULE + len(FAMS) * len(FAMRULES) * 2
NBUCK = B_TIR + 1
TOL = {'ref_noise': 0.01, 'path_ptracer_abs': 0.03, 'path_ptracer_sig': 2.0, 'q_vs_p_abs': 0.01, 'q_vs_p_sig': 3.0, 'addr_c3_max': 0.001,
       'identity_max': 1e-5, 'null_pts_min': 0.003, 'null_sig': 2.0, 'null_total_rel': 0.005, 'integrity_roi_rel': 1e-4,
       'integrity_pix_abs_rel': 1e-5, 'integrity_pix_frac': 0.999, 'mat_change_min': 0.03, 'mat_se_frac': 1 / 3,
       'f4c_min_LZ_P': 0.10, 'f4c_min_LZ': 0.01, 'f4c_rel_se_max': 0.10, 'econ_ratio': 1.5, 'jk_min_full_blocks': 20,
       'roi_min_pix': 64}
WL_V0 = ['S', 'R', 'M', 'N', 'L', 'S_moved']
WL_V1 = ['S', 'R']
NEW_FV = [('S105', 'V0'), ('R001', 'V0')] + [(f, c) for c in ('V0', 'VCL') for f in ('LZ', 'LZ_O', 'LZ_M', 'LZ_moved', 'LZ_P')] + \
         [(f, 'VTL') for f in ('LZ', 'LZ_M', 'LZ_P')] + [('S', 'VCS'), ('S', 'VCC')]
PTRACER_FV = [('LZ', 'V0'), ('LZ', 'VCL'), ('LZ_M', 'VCL')]
# ROIs where the light tracer has zero probability by construction because the camera sees a delta (smooth) dielectric surface first:
# these ROI names of a fixture whose object kind is smooth dielectric (common_b.SMOOTH_DIEL). WL119A's rule (analyzeA_d01.PTRACER_NA:
# 'object' of S, M, L, S_moved) extended to the new smooth fixtures (S105, LZ, LZ_M, LZ_P, LZ_moved) and the through-lens ROIs; the
# rough (R, R001), opaque (LZ_O) and empty-room (N) objects are not delta-first and use the ptracer wherever a ptracer reference exists.
PTRACER_NA_ROI = {'object', 'through_focal', 'through_annulus'}


def ptracer_na(fix, nm):
    """True iff the light tracer is structurally zero on ROI nm of fixture fix (see PTRACER_NA_ROI)."""
    return nm in PTRACER_NA_ROI and CB.FIX[fix]['object']['kind'] in CB.SMOOTH_DIEL


# WL119A dec bucket index -> WL119B bucket (tags consume no random numbers: identical walks under the WL119A seeds)
WL_MAP = {0: B_TOTAL, 1: B_EMITVIS}
for _r in range(3):
    for _f in range(2):
        for _e in range(3):
            WL_MAP[2 + _r * 6 + _f * 3 + _e] = B_RULE + _r * 6 + _f * 3 + _e
for _e in range(3):
    WL_MAP[20 + _e] = B_BCOV + _e; WL_MAP[23 + _e] = B_DMED + _e
for _r in range(3):
    for _c in range(3):
        WL_MAP[26 + _r * 3 + _c] = B_ADDR + _r * 3 + _c


def rb(r, fam, ev):
    return B_RULE + r * 6 + fam * 3 + ev


def low_b(r):
    return [rb(r, f, e) for f in (0, 1) for e in (0, 1)]


def high_b(r):
    return [rb(r, 0, 2), rb(r, 1, 2)]


def famrule_b(f, k, hi):
    return B_FAMRULE + (f * len(FAMRULES) + k) * 2 + hi


class Launches:
    """Per-launch ROI means [L, R, K] (RGB summed, radiance) with spp weights: full weighted mean and delete-one-launch means."""

    def __init__(self, X, w):
        self.X = np.asarray(X, np.float64); self.w = np.asarray(w, np.float64)
        S = (self.X * self.w[:, None, None]).sum(0); W = self.w.sum()
        self.full = S / W
        self.loo = (S[None] - self.X * self.w[:, None, None]) / (W - self.w)[:, None, None]

    def stat(self, f):
        v = f(self.full)
        loo = np.array([f(x) for x in self.loo], np.float64)
        n = len(loo); ok = np.isfinite(loo)
        if ok.sum() < 2:
            return float(v), float('nan')
        m = loo[ok].mean()
        return float(v), float(math.sqrt((n - 1) / n * ((loo[ok] - m) ** 2).sum()))


def load_dec(root, fix, cam):
    A = root / 'A'
    zs = [np.load(A / f'dec_{fix}_{cam}_s{k}.npz') for k in (0, 1)]
    names = [str(x) for x in zs[0]['roi_names']]
    sys.path.insert(0, str(HERE))
    import stageA_b as SA
    rois = SA.roi_masks(root, fix, cam)
    npix = np.array([rois[n].sum() for n in names], np.float64)
    X, w = [], []
    for z in zs:
        lr = SB.lum(z['launch_roi']); ls = np.asarray(z['launch_spp'], np.float64)
        for i in range(lr.shape[0]):
            X.append(lr[i] / (ls[i] * npix[:, None])); w.append(ls[i])
    return zs, names, rois, Launches(X, w)


def ref_stats(root, fix, cam, m, norm=None):
    """(mean, se) of the path reference ROI mean and the ptracer one (if present): pass jackknife (new FVs: 4 passes; WL119A: 2 halves).
    The ROI mean is the radiance sum over the mask m divided by `norm` (default m.sum(); fv_metrics passes the number of the ROI's
    pixels that are visible in the fixture's own class map, the same normalisation as Q)."""
    A = root / 'A'; WA = root / 'wl119a' / 'A'
    nrm = float(m.sum()) if norm is None else float(norm)
    out = {}
    for integ in ('path', 'ptracer'):
        files = sorted(A.glob(f'ref_{fix}_{cam}_{integ}_p*.npy')) or sorted(WA.glob(f'ref_{fix}_{cam}_{integ}_h*.npy'))
        if not files:
            continue
        vals = [float(SB.lum(np.load(f))[m].sum()) / nrm for f in files]
        n = len(vals); mu = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
        out[integ] = {'mean': mu, 'se': se, 'n_pass': n}
    return out


def own_visible(root, fix, cam):
    """Class-map criterion: bool [RES, RES], True on the pixels whose primary ray does not end on an occluder, the LZ_P plate or a miss
    (class != -1) in the fixture-view's OWN class map (A/masks_<fix>_<cam>.npz; stage A0 writes it for every fixture-view); None if
    that file is missing (the criterion is then not applied and the FV records why)."""
    fn = Path(root) / 'A' / f'masks_{fix}_{cam}.npz'
    return (np.load(fn)['cls'] != -1) if fn.exists() else None


def _scaled(st, s):
    """(value, se) of a launch statistic multiplied by the constant s (ROI-mean normalisation)."""
    return (st[0] * s, st[1] * s)


def fv_metrics(args):
    """Stage A metrics of one fixture-view (see the module docstring for the ROI applicability rules): R['rois'] holds the applicable
    ROIs only; R['rois_skipped'] maps every skipped ROI to its reason; R['roi_source'] / R['class_map'] say whose class map defined the
    ROIs and whether the class-map criterion was applied."""
    root, fix, cam = args
    root = Path(root)
    zs, names, rois, L = load_dec(root, fix, cam)
    import stageA_b as SA
    src = SA.roi_source(fix, cam)
    vis = own_visible(root, fix, cam)
    R = {'fix': fix, 'cam': cam, 'rois': {}, 'rois_skipped': {}, 'roi_source': src}
    srcs = sorted({src} | {nm.split(':', 1)[0] for nm in names if ':' in nm})
    if srcs == [fix]:
        R['class_map'] = 'not needed: every ROI comes from the fixture-view\'s own class map'
    elif vis is not None:
        R['class_map'] = (f'applied: ROIs from the class map(s) of {", ".join(s for s in srcs if s != fix)} intersected with the pixels that '
                          f'are not occluder / plate / miss (cls != -1) in masks_{fix}_{cam}.npz')
    else:
        R['class_map'] = f'not applied: masks_{fix}_{cam}.npz missing (the ROIs of {", ".join(srcs)} are used unchanged)'
    dec = 0.5 * (zs[0]['dec'].astype(np.float64) + zs[1]['dec'].astype(np.float64))
    tot_img = SB.lum(dec[..., B_TOTAL, :]); mt = max(float(tot_img.mean()), 1e-30)
    # accounting identities (pixel max relative to the image mean)
    ident = {}
    for r, rn in enumerate(RULES):
        s = SB.lum(dec[..., B_RULE + r * 6:B_RULE + r * 6 + 6, :].sum(2) + dec[..., B_EMITVIS, :])
        ident[rn] = float(np.abs(s - tot_img).max() / mt)
    ident['families'] = float(np.abs(SB.lum(dec[..., B_FAM:B_FAM + len(FAMS), :].sum(2)) - tot_img).max() / mt)
    for k, rn in enumerate(FAMRULES):
        s = SB.lum(sum(dec[..., famrule_b(f, k, h), :] for f in range(len(FAMS)) for h in (0, 1)) + dec[..., B_EMITVIS, :])
        ident[f'famrule_{rn}'] = float(np.abs(s - tot_img).max() / mt)
    R['identity_max_rel'] = ident
    R['identity_ok'] = bool(max(ident.values()) <= TOL['identity_max'])
    # WL119A integrity
    if fix in WL_V0 and cam == 'V0' or fix in WL_V1 and cam == 'V1':
        integ = {'per_bucket_max_roi_rel': 0.0, 'pix_frac_within': 1.0}
        for k in (0, 1):
            wl = np.load(root / 'wl119a' / 'A' / f'dec_{fix}_{cam}_s{k}.npy').astype(np.float64)
            new = zs[k]['dec'].astype(np.float64)
            for a, b in WL_MAP.items():
                da = SB.lum(wl[..., a, :]); db = SB.lum(new[..., b, :])
                for nm in names:
                    m = rois[nm]
                    tot = max(float(SB.lum(wl[..., 0, :])[m].sum()), 1e-30)
                    integ['per_bucket_max_roi_rel'] = max(integ['per_bucket_max_roi_rel'], float(abs((da - db)[m].sum()) / tot))
                within = np.abs(da - db) <= TOL['integrity_pix_abs_rel'] * np.maximum(SB.lum(wl[..., 0, :]), 1e-30)
                integ['pix_frac_within'] = min(integ['pix_frac_within'], float(within.mean()))
        integ['ok'] = bool(integ['per_bucket_max_roi_rel'] <= TOL['integrity_roi_rel'] and integ['pix_frac_within'] >= TOL['integrity_pix_frac'])
        R['wl119a_integrity'] = integ
    for ri, nm in enumerate(names):
        m = rois[nm]
        n0 = int(m.sum())
        if n0 < TOL['roi_min_pix']:
            R['rois_skipped'][nm] = f'{n0} < {TOL["roi_min_pix"]} pixels in the ROI source mask'
            continue
        msrc = nm.split(':', 1)[0] if ':' in nm else src        # the fixture whose class map defined this ROI
        if msrc != fix and vis is not None:
            n1 = int((m & vis).sum())                            # class-map criterion: visible in this fixture-view
            if n1 < TOL['roi_min_pix']:
                R['rois_skipped'][nm] = (f'class-map criterion: {n1} of the {n0} pixels of {msrc}\'s ROI are not occluder / plate / miss '
                                         f'(cls != -1) in the own class map of {fix}@{cam} (< {TOL["roi_min_pix"]}): no signal in this fixture')
                continue
        else:
            n1 = n0
        nsc = n0 / n1                                            # ROI sums over the source pixels -> means over the visible pixels
        x = {'npix': n1, 'npix_roi_source': n0}
        q, qs = _scaled(L.stat(lambda M: M[ri, B_TOTAL]), nsc)
        x['Q'] = {'mean': q, 'se': qs}
        refs = ref_stats(root, fix, cam, m, norm=n1)
        if 'path' in refs and refs['path']['mean'] == 0.0 and q == 0.0:
            R['rois_skipped'][nm] = 'P = Q = 0 (no signal in this fixture)'
            continue
        if 'path' in refs:
            p, ps = refs['path']['mean'], refs['path']['se']
            x['P_path'] = refs['path']; x['P_path_noise_rel'] = ps / p if p > 0 else float('nan')
            x['Q_vs_P_rel'] = (q - p) / p if p > 0 else float('nan')
            x['Q_qualified'] = bool(abs(q - p) <= TOL['q_vs_p_abs'] * p + TOL['q_vs_p_sig'] * math.hypot(qs, ps))
            if 'ptracer' in refs:
                t, ts = refs['ptracer']['mean'], refs['ptracer']['se']
                x['P_ptracer'] = refs['ptracer']; x['path_vs_ptracer_rel'] = (t - p) / p if p > 0 else float('nan')
                x['path_ptracer_agree'] = bool(abs(t - p) <= TOL['path_ptracer_abs'] * p + TOL['path_ptracer_sig'] * math.hypot(ps, ts))
            x['ptracer_structurally_na'] = ptracer_na(fix, nm)
            na = x['ptracer_structurally_na'] or 'ptracer' not in refs
            x['ref_qualified'] = bool(x['P_path_noise_rel'] <= TOL['ref_noise'] and (x['Q_qualified'] if na else x['path_ptracer_agree']))
            x['ref_qualified_by'] = 'Q (independent implementation)' if na else 'ptracer'

        def share(bs, ri=ri):
            return L.stat(lambda M: sum(M[ri, b] for b in bs) / M[ri, B_TOTAL] if M[ri, B_TOTAL] > 0 else float('nan'))

        def c3_over_high(M, r, ri=ri):
            hh = M[ri, high_b(r)[0]] + M[ri, high_b(r)[1]]
            return M[ri, B_ADDR + r * 3 + 2] / hh if hh > 0 else float('nan')
        x['EMITVIS'] = share([B_EMITVIS])
        for r, rn in enumerate(RULES):
            e = {}
            e['LOW'] = share(low_b(r)); e['HIGH'] = share(high_b(r))
            # ROI-mean radiance (RGB sum) of the rule's HIGH (REACH e3+ + UNREACH e3+), launch-jackknife SE, visible-pixel normalisation
            e['HIGH_radiance'] = _scaled(L.stat(lambda M, r=r: M[ri, high_b(r)[0]] + M[ri, high_b(r)[1]]), nsc)
            e['LOW_REACH'] = share([rb(r, 0, 0), rb(r, 0, 1)]); e['LOW_UNREACH'] = share([rb(r, 1, 0), rb(r, 1, 1)])
            e['e1'] = share([rb(r, 0, 0), rb(r, 1, 0)]); e['e2'] = share([rb(r, 0, 1), rb(r, 1, 1)])
            e['addr'] = {f'c{c + 1}': share([B_ADDR + r * 3 + c]) for c in range(3)}
            # class-3 share of HIGH: undefined (NaN) without HIGH radiance (no degenerate 0 / 1e-300 = 0)
            e['addr_c3_over_HIGH'] = L.stat(lambda M, r=r: c3_over_high(M, r))
            e['addr_consistent'] = bool(e['addr_c3_over_HIGH'][0] <= TOL['addr_c3_max']) if math.isfinite(e['addr_c3_over_HIGH'][0]) else None
            x[rn] = e
        x['families'] = {fn: share([B_FAM + f]) for f, fn in enumerate(FAMS)}
        x['family_rule'] = {fn: {rn: {'LOW': share([famrule_b(f, k, 0)]), 'HIGH': share([famrule_b(f, k, 1)])} for k, rn in enumerate(FAMRULES)}
                            for f, fn in enumerate(FAMS)}
        x['TIR'] = share([B_TIR])
        x['Bcov'] = share([B_BCOV + e for e in range(3)]); x['dmed_R1'] = share([B_DMED + e for e in range(3)])
        R['rois'][nm] = x
    # mean rays per sample of the complete estimator (descriptive cost)
    rc = 0.5 * (zs[0]['rc'].astype(np.float64) + zs[1]['rc'].astype(np.float64))
    R['rays_per_sample_LOWscope'] = {rn: {'segments': float(rc[..., r].mean()), 'shadow': float(rc[..., NRULE + r].mean())} for r, rn in enumerate(RULES)}
    return R


def null_invariance(fvm, a, b, prefix_b=''):
    """|Delta LOW share| per rule and ROI between fixture-views a (null object) and b (empty room); total invariant. Only ROIs applicable
    in both fixture-views are compared. The total compares the radiance summed over the SAME ROI-source pixels (Q x npix /
    npix_roi_source), so it does not depend on either fixture-view's class-map visible-pixel count."""
    out = {}
    for nm, xa in fvm[a]['rois'].items():
        xb = fvm[b]['rois'].get(prefix_b + nm)
        if xb is None:
            continue
        row = {}
        for rn in RULES:
            d = xa[rn]['LOW'][0] - xb[rn]['LOW'][0]; se = math.hypot(xa[rn]['LOW'][1], xb[rn]['LOW'][1])
            row[rn] = {'delta_LOW_share': d, 'se': se, 'ok': bool(abs(d) <= max(TOL['null_pts_min'], TOL['null_sig'] * se)),
                       'delta_REACH_minus_UNREACH': (xa[rn]['LOW_REACH'][0] - xa[rn]['LOW_UNREACH'][0]) - (xb[rn]['LOW_REACH'][0] - xb[rn]['LOW_UNREACH'][0])}
        ka = xa['npix'] / xa.get('npix_roi_source', xa['npix']); kb = xb['npix'] / xb.get('npix_roi_source', xb['npix'])
        qa, qb = xa['Q']['mean'] * ka, xb['Q']['mean'] * kb
        row['total_rel'] = (qa - qb) / qb if qb > 0 else float('nan')
        row['total_invariant'] = bool(abs(row['total_rel']) <= TOL['null_total_rel'] +
                                      2 * math.hypot(xa['Q']['se'] * ka, xb['Q']['se'] * kb) / max(qb, 1e-30))
        out[nm] = row
    rules_ok = {rn: bool(all(r[rn]['ok'] for r in out.values())) for rn in RULES}
    return {'per_roi': out, 'rule_invariant': rules_ok, 'total_invariant': bool(all(r['total_invariant'] for r in out.values()))}


def high_img(z, r):
    d = z['dec'].astype(np.float64)
    return d[..., high_b(r)[0], :] + d[..., high_b(r)[1], :]


def launch_high_blocks(z, r):
    """Per-launch 8 x 8-block means [L, nb] (RGB summed, radiance) of rule r's HIGH (REACH e3+ + UNREACH e3+) from a dec file's
    per-launch block sums (unmasked: valid on blocks entirely inside a ROI), or None if the file does not carry both buckets."""
    if 'launch_blk' not in z.files or 'blk_buckets' not in z.files:
        return None
    bb = [int(b) for b in z['blk_buckets']]
    if rb(r, 0, 2) not in bb or rb(r, 1, 2) not in bb:
        return None
    lb = SB.lum(z['launch_blk'])                                   # [L, nb, nbk]
    ls = np.asarray(z['launch_spp'], np.float64)
    return (lb[:, :, bb.index(rb(r, 0, 2))] + lb[:, :, bb.index(rb(r, 1, 2))]) / (ls[:, None] * SB.BLOCK * SB.BLOCK)


def change_metric(root, fa, fb, cam, roi, rule='R1'):
    """Debiased relative RMS of the HIGH change fa -> fb in ROI `roi` of fa's ROI set, normalised by fa's HIGH (WL119A C0 form; value
    'eps_masked' on the ROI's 8 x 8 blocks with >= 16 ROI pixels, masked pixel means). SE ('se', used by the gates): launch-level jackknife
    (stats_b.debiased_launch; two samples = seeds 0 / 1, launch i of fa paired with launch i of fb, each launch its own random stream) of
    the same metric on the blocks entirely inside the ROI, from the per-launch block sums of the rule's HIGH buckets of the four renders
    fa / fb x s0 / s1 (X = 2 HIGH_fa - HIGH_fb, H = HIGH_fa); its value on those blocks is 'eps_full_blocks'. The WL119A C0 block
    bootstrap SE is kept as 'se_bootstrap' and becomes 'se' only if fewer than TOL['jk_min_full_blocks'] full blocks (or no per-launch
    blocks of the rule, unequal launch counts, or < 2 launches per seed) exist ('se_kind' names the SE used). The gate value 'eps' is
    the estimand of 'se': eps_full_blocks with the jackknife, eps_masked with the bootstrap fallback."""
    import stageA_b as SA
    A = root / 'A'; r = RULES.index(rule)
    za = [np.load(A / f'dec_{fa}_{cam}_s{k}.npz') for k in (0, 1)]; zb = [np.load(A / f'dec_{fb}_{cam}_s{k}.npz') for k in (0, 1)]
    m = SA.roi_masks(root, fa, cam).get(roi)
    if m is None:
        return {'eps': float('nan'), 'se': float('nan'), 'blocks': 0}
    if SA.roi_source(fa, cam) != SA.roi_source(fb, cam):          # e.g. the rigid edit: receivers in both fixture-views
        mb = SA.roi_masks(root, fb, cam).get(roi)
        m = m & mb if mb is not None else np.zeros_like(m)
    d1 = high_img(za[0], r) - high_img(zb[0], r); d2 = high_img(za[1], r) - high_img(zb[1], r)
    h1, h2 = high_img(za[0], r), high_img(za[1], r)
    a, w, _ = SB.blocks(d1, m); c, _, _ = SB.blocks(d2, m); hb1, _, _ = SB.blocks(h1, m); hb2, _, _ = SB.blocks(h2, m)
    if len(w) == 0:
        return {'eps': float('nan'), 'se': float('nan'), 'blocks': 0}
    num = w * a * c; den = w * hb1 * hb2

    def val(idx):
        dd = den[idx].sum()
        return math.sqrt(max(num[idx].sum(), 0) / dd) if dd > 0 else float('nan')
    v = val(np.arange(len(w))); rng = np.random.default_rng(0)
    bs = [val(rng.integers(0, len(w), len(w))) for _ in range(200)]
    se_boot = float(np.nanstd(bs))
    out = {'eps': v, 'se_bootstrap': se_boot, 'blocks': int(len(w))}
    _, cs = SB.block_ok(m)
    full = cs >= SB.BLOCK * SB.BLOCK                               # blocks entirely inside the ROI (per-launch block sums are unmasked)
    out['full_blocks'] = int(full.sum())
    la = [launch_high_blocks(z, r) for z in za]; lb_ = [launch_high_blocks(z, r) for z in zb]
    why = None
    if any(x is None for x in la + lb_):
        why = f'no per-launch {rule} HIGH blocks'
    elif any(x.shape != y.shape for x, y in zip(la, lb_)):
        why = 'unequal launch counts of fa and fb'
    elif out['full_blocks'] < TOL['jk_min_full_blocks']:
        why = f'{out["full_blocks"]} < {TOL["jk_min_full_blocks"]} full blocks'
    elif min(la[0].shape[0], la[1].shape[0]) < 2:
        why = '< 2 launches per seed'
    if why is None:
        # the gate tests a value and an SE of the SAME estimand: the full-block metric with its launch-jackknife SE ('eps'); the masked-
        # pixel value over all blocks with >= 16 ROI pixels is kept as 'eps_masked'
        jk = SB.debiased_launch(2 * la[0] - lb_[0], la[0], 2 * la[1] - lb_[1], la[1], full, cs)
        out.update(eps=jk['eps'], eps_masked=v, se=jk['se'], se_kind='launch_jackknife', eps_full_blocks=jk['eps'], n_eff_full_blocks=jk['n_eff'],
                   launches=[int(la[0].shape[0]), int(la[1].shape[0])])
    else:
        out.update(eps_masked=v, se=se_boot, se_kind=f'block_bootstrap (fallback: {why})')
    return out


def lens_gates(root, fvm):
    g = {}
    th = change_metric(root, 'LZ', 'LZ_M', 'VTL', 'through_focal')
    g['through_lens_HIGH_change_LZ_vs_LZ_M'] = dict(th, ok=bool(th['eps'] >= TOL['mat_change_min'] and th['se'] <= TOL['mat_se_frac'] * th['eps']))
    ed = change_metric(root, 'LZ', 'LZ_moved', 'V0', 'receiver')
    g['edit_response_LZ_to_LZ_moved'] = dict(ed, ok=bool(ed['eps'] >= TOL['mat_change_min'] and ed['se'] <= TOL['mat_se_frac'] * ed['eps']))
    for fix, mn in (('LZ_P', TOL['f4c_min_LZ_P']), ('LZ', TOL['f4c_min_LZ'])):
        x = fvm.get(f'{fix}_VTL', {}).get('rois', {}).get('through_focal')
        if x is None:
            g[f'F4c_share_{fix}_VTL'] = {'ok': False, 'reason': 'no through-lens ROI'}; continue
        v, se = x['families']['F4c_controlled_reentry']
        g[f'F4c_share_{fix}_VTL'] = {'share': v, 'se': se, 'min': mn, 'ok': bool(v >= mn and se <= TOL['f4c_rel_se_max'] * v)}
    g['all_ok'] = bool(all(v.get('ok') for v in g.values() if isinstance(v, dict)))
    return g


def _rel_std(x):
    """Relative standard deviation (ddof 1) along axis 0 (replicas); NaN where the replica mean is not positive (zero signal: undefined,
    never a division by ~0)."""
    x = np.asarray(x, np.float64)
    mu = x.mean(0); sd = x.std(0, ddof=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(mu > 0, sd / np.where(mu > 0, mu, 1.0), np.nan)


def _nanmed(v):
    """Median of the finite entries of v (NaN if there is none)."""
    v = np.asarray(v, np.float64).ravel(); v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float('nan')


def _ci95(v):
    """[q2.5, q97.5] of the finite bootstrap values, or None with fewer than 2 finite values."""
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) >= 2 else None


def _fin(v):
    """float(v) if finite, else None (JSON-friendly undefined values)."""
    return float(v) if v is not None and math.isfinite(float(v)) else None


def low_burden(root):
    """Deployable-LOW noise per rule, ROI and spp from the deploy replicas (16 replicas per spp; ROI sums and unmasked 8 x 8 block sums
    of every rule's LOW from the same camera passes).
      * ROI level: relative std of the ROI-mean LOW over the replicas; None when the ROI's LOW mean is 0 (no division by ~0).
      * Block level: the 8 x 8 blocks entirely inside the ROI ('blocks_full') that carry LOW signal under the rule, i.e. whose LOW mean
        over ALL replicas is positive ('blocks_informative', fixed once from all replicas, so every bootstrap draw uses the same blocks
        and the shared replica draw keeps the pairing); zero-signal blocks (e.g. the black LZ_P plate) have no defined relative std and
        are excluded; block_median_rel_std = median over the informative blocks (None without one).
      * Replica-bootstrap CIs draw ONE resample of the replicas per iteration and apply it to every rule (the rules are tallied from the
        same camera passes); a draw in which a block's resampled mean is 0 leaves that block out of that draw's median.
      * Economic co-criterion (16 spp): ratio of a rule's block-median relative std to R1's on the blocks informative for BOTH rules
        ('ratio_blocks'; zero-signal blocks excluded), with the paired bootstrap CI; economically_disfavoured iff ratio > 1.5 and the
        CI's lower bound > 1.5 (unchanged rule). The ratio, its CI and economically_disfavoured are None (with 'ratio_note') when no
        block is informative for both rules or R1's median there is 0 / undefined: never a division by ~0.
      * heavy_tail_max_replica_share: largest replica's share of the summed ROI LOW (None when that sum is 0); rays_per_sample per
        ROI pixel; no_signal: the ROI's LOW is 0 in every replica."""
    A = root / 'A'
    out = {}
    nboot = 200
    i1 = RULES.index('R1')
    for fn in sorted(A.glob('deploy_*_spp*.npz')):
        z = np.load(fn)
        tag = fn.stem.replace('deploy_', '')
        names = [str(x) for x in z['roi_names']]; npix = z['roi_npix']
        low = SB.lum(z['low_roi'])                     # [nrep, R, NRULE]
        blk = SB.lum(z['low_blk'])                     # [nrep, nb, NRULE]
        rc = z['rc_roi']                               # [nrep, R, NRC]
        spp = int(z['spp']); nrep = low.shape[0]
        import stageA_b as SA
        fix, cam = tag.split('_spp')[0].rsplit('_', 1)
        rois = SA.roi_masks(root, fix, cam)
        rng = np.random.default_rng(0)
        for ri, nm in enumerate(names):
            if npix[ri] < TOL['roi_min_pix']:
                continue
            _, cs = SB.block_ok(rois[nm])
            full = cs >= SB.BLOCK * SB.BLOCK               # blocks entirely inside the ROI
            J = rng.integers(0, nrep, (nboot, nrep))       # one replica resample per bootstrap iteration, shared by every rule
            bx = blk[:, full, :]                           # [nrep, nfull, NRULE]
            inf = bx.mean(0) > 0                           # [nfull, NRULE] informative blocks (positive LOW mean over all replicas)
            brel = _rel_std(bx)                            # [nfull, NRULE]
            brel_b = [_rel_std(bx[j]) for j in J]          # per draw [nfull, NRULE]
            row = {}
            for r, rn in enumerate(RULES):
                x = low[:, ri, r]
                ir = inf[:, r]
                bs_rel = [float(_rel_std(x[j])) for j in J]
                bs_bmed = [_nanmed(b[ir, r]) for b in brel_b] if ir.any() else []
                row[rn] = {'roi_mean_rel_std': _fin(_rel_std(x)), 'roi_mean_rel_std_ci95': _ci95(bs_rel),
                           'block_median_rel_std': _fin(_nanmed(brel[ir, r])) if ir.any() else None,
                           'block_median_rel_std_ci95': _ci95(bs_bmed),
                           'heavy_tail_max_replica_share': float(x.max() / x.sum()) if x.sum() > 0 else None,
                           'rays_per_sample': float((rc[:, ri, r] + rc[:, ri, NRULE + r]).mean() / npix[ri]),
                           'blocks_full': int(full.sum()), 'blocks_informative': int(ir.sum()), 'no_signal': bool(not (x > 0).any())}
            # economically disfavoured vs R1 (16 spp only): ratio of block-median rel std on the blocks informative for both rules,
            # paired bootstrap CI of the ratio excluding 1.5
            if spp == 16:
                for r, rn in enumerate(RULES):
                    if rn == 'R1':
                        continue
                    both = inf[:, r] & inf[:, i1]
                    ent = {'ratio_to_R1': None, 'ratio_to_R1_ci95': None, 'economically_disfavoured': None, 'ratio_blocks': int(both.sum())}
                    m1 = _nanmed(brel[both, i1]) if both.any() else float('nan')
                    mr = _nanmed(brel[both, r]) if both.any() else float('nan')
                    if not both.any():
                        ent['ratio_note'] = 'no block with positive LOW under both this rule and R1'
                    elif not (m1 > 0 and math.isfinite(mr)):
                        ent['ratio_note'] = "R1's block-median relative std is 0 or undefined on the blocks informative for both rules"
                    else:
                        br = []
                        for b in brel_b:
                            d, n = _nanmed(b[both, i1]), _nanmed(b[both, r])
                            br.append(n / d if d > 0 and math.isfinite(n) else float('nan'))
                        ratio = mr / m1; ci = _ci95(br)
                        ent.update(ratio_to_R1=ratio, ratio_to_R1_ci95=ci,
                                   economically_disfavoured=(bool(ratio > TOL['econ_ratio'] and ci[0] > TOL['econ_ratio']) if ci else None))
                        if ci is None:
                            ent['ratio_note'] = 'fewer than 2 bootstrap draws with a defined ratio'
                    row[rn].update(ent)
            out.setdefault(f'{fix}_{cam}', {}).setdefault(nm, {})[f'spp{spp}'] = row
    return out


def main(root):
    root = Path(root)
    fvs = [(f, 'V0') for f in WL_V0] + [(f, 'V1') for f in WL_V1] + NEW_FV
    with ProcessPoolExecutor(max_workers=min(8, len(fvs))) as ex:
        res = list(ex.map(fv_metrics, [(str(root), f, c) for f, c in fvs]))
    fvm = {f'{r["fix"]}_{r["cam"]}': r for r in res}
    out = {'rules': TOL, 'fixture_views': fvm}
    out['scope'] = ('B vs Bcov is not re-run for the new WL119B fixture-views: the original ECRO estimator B and its coverage were measured '
                    'in WL119A (rule and verdicts retained unchanged); here the Bcov share of Q per ROI is descriptive only')
    out['null_invariance'] = {'M_vs_N_V0': null_invariance(fvm, 'M_V0', 'N_V0'), 'LZ_M_vs_N_V0': null_invariance(fvm, 'LZ_M_V0', 'N_V0', prefix_b='LZ:')}
    out['ior_continuity_V0'] = {f: {nm: {'R1_LOW': x['R1']['LOW'], 'R1_HIGH': x['R1']['HIGH'], 'R1n_LOW': x['R1n']['LOW'],
                                         'R1_c3_over_HIGH': x['R1']['addr_c3_over_HIGH'], 'Q': x['Q']}
                                    for nm, x in fvm[f'{f}_V0']['rois'].items()} for f in ('N', 'M', 'S105', 'S')}
    out['lens_gates'] = lens_gates(root, fvm)
    out['low_burden'] = low_burden(root)
    na = root / 'A' / 'nullaudit.json'
    out['null_interface_audit'] = json.loads(na.read_text()) if na.exists() else None
    out['address_class3_max'], out['summary'] = summarize(fvm, out)
    tmp = root / 'A' / 'stageA.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, root / 'A' / 'stageA.json')
    print(json.dumps(out['summary'], default=float)[:3000], flush=True)


def summarize(fvm, out):
    """(address_class3_max, summary) of stageA.json from the per-FV records fvm and the lens gates / null invariance in out.
    address_class3_max: per rule, the descriptive point maximum of the class-3 share of HIGH over the applicable ROIs with a defined
    share (NaN-safe; None if no ROI has one). Q_qualified / references_qualified of a fixture-view are taken over its APPLICABLE ROIs
    only: skipped ROIs (fixture_views[fv]['rois_skipped']: < 64 pixels, the class-map criterion, P = Q = 0) are not in its 'rois' and
    never make it unqualified; summary.rois_skipped lists their names per fixture-view."""
    addr = {}
    for key, r in fvm.items():
        for nm, x in r['rois'].items():
            for rn in RULES:
                addr.setdefault(rn, {})[f'{key}:{nm}'] = x[rn]['addr_c3_over_HIGH'][0]
    amax = {rn: max((u for u in v.values() if u is not None and math.isfinite(u)), default=None) for rn, v in addr.items()}
    q_ok = {k: all(x.get('Q_qualified', True) for x in r['rois'].values()) for k, r in fvm.items()}
    ref_ok = {k: all(x.get('ref_qualified', True) for x in r['rois'].values()) for k, r in fvm.items()}
    integ = {k: r['wl119a_integrity']['ok'] for k, r in fvm.items() if 'wl119a_integrity' in r}
    summary = {'identity_ok_all': all(r['identity_ok'] for r in fvm.values()), 'wl119a_integrity_ok_all': all(integ.values()),
               'Q_qualified': q_ok, 'references_qualified': ref_ok, 'lens_gates_ok': out['lens_gates']['all_ok'],
               'null_M_rule_invariant': out['null_invariance']['M_vs_N_V0']['rule_invariant'],
               'address_class3_max': amax,
               # names only (the reasons are in fixture_views[fv]['rois_skipped'])
               'rois_skipped': {k: sorted(r['rois_skipped']) for k, r in fvm.items() if r.get('rois_skipped')}}
    return amax, summary


if __name__ == '__main__':
    main(sys.argv[1])
