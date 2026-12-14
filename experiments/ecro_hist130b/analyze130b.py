"""WL130B analysis (CPU): historical loss reproduction, matched-family information preservation, learned-response utility, verdicts.
  python analyze130b.py  -> OUT/analysis/analysis130b.json

Arms (per workload; images [res, res, 3]):
  R0  exact probe (historical 'ref': exact point / direction, exact walk), two camera seeds
  R1  historical native scalar output chain ('base': ECRO table SA1m1 on the object, the 25 cm room patch R1 for class-1 reads) with
      the EXACT source and exact local transport (the WL123A oracle-level output chain), same camera paths as R0
  R2  historical uniform fine oracle ('uni': WL123A fine tiers SA16m16 sphere / R16 + SA4m256 lens), same camera paths as R0
  R3  WL130 composition, physical response (B4), two independent halves (maps half h + camera seed h)
  R4  WL130 composition, frozen learned response (C2_s13001 'R4a', C2_s13002 'R4b'), two independent halves
  B0  diagnostic: WL128 oracle exits on exact atoms (sphere: exact per-hit E_dir instead of the RoomState cells)
Estimands: 'match' = the matched family on the scene's loss-ROI class (sphere: class-2 BOUNCE1; lens: class-1 FIX through the object;
probe130b docstring); 'high' = the historical class-1 + class-2 HIGH (WL123A Stage B est 'high'); 'cls' = the historical HIGH of the
loss-ROI class (sphere c2, lens c1). R3 / R4 / B0 estimate the matched family only.
Metric: the historical debiased relative L2 (analyzeD_b: eps = sqrt(max(sum w (a - b)(c - d), 0) / sum w b d) over 8 x 8 blocks of the
ROI, pooled over the scene's workloads; a, c the arm on two independent realisations, b, d the reference on two independent
realisations). V1 uses the historical estimator itself (analyzeD_b.metric: launch jackknife on the full blocks, arm and reference on
the same camera paths). Every primary comparison uses the masked-pixel block bootstrap form (analyzeD_b.boot_parts, the historical
fallback) for every arm alike, because R3 / R4 do not share the reference's camera paths. Verdict of a row: analyzeD_b.judge (three-
state at tol 0.05, ADEQUATE needs SE <= 0.015, bootstrap rows need n_eff >= 20).
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_oi123a', 'ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402
import common_b as CB  # noqa: E402
import analyzeD_b as AD  # noqa: E402
import stats_b as SB  # noqa: E402

TOL = AD.TOL
HB_R = 0.03125 / 4
CUR = {'R3': 'B4', 'R4a': 'C2_s13001', 'R4b': 'C2_s13002', 'B0': 'B0'}
HIST = {'R0': 'ref', 'R1': 'base', 'R2': 'uni'}
RULES = {
    'metric': __doc__.split('Metric: ')[1].split('\n"""')[0] if 'Metric: ' in __doc__ else None,
    'meaningful_improvement': 'of Y over X (same scene, same estimand, same reference R0): delta = e(X) - e(Y) >= tol (0.05) and '
                              'delta - 1.96 se_delta > 0, se_delta = hypot(se_X, se_Y) (conservative: the shared reference is ignored)',
    'no_meaningful_improvement': 'delta + 1.96 se_delta < tol',
    'resolution': 'three-state verdict of e(Y) ADEQUATE (eps <= 0.05, SE <= 0.015, n_eff >= 20 for bootstrap rows)',
    'partial_recovery': 'meaningful improvement and not resolution',
    'unresolved_comparison': 'neither meaningful improvement nor no meaningful improvement established',
    'loss_present': 'three-state verdict of e(R1) on the matched estimand INADEQUATE (eps - 2 SE > 0.05)',
    'V1': 'historical estimand (high), historical estimator (launch jackknife), R1 vs R0 per scene pooled: reproduced iff INADEQUATE and '
          'for every workload |e_new - e_wl123a| <= max(3 hypot(se_new, se_wl123a), 0.1 e_wl123a) (e_wl123a: the same estimator on '
          'the preserved WL123A Stage B npz of that workload). SUPPORTED: reproduced on every tested scene; CONDITIONALLY_SUPPORTED: '
          'INADEQUATE on every tested scene, a numeric agreement missed; NOT_SUPPORTED: ADEQUATE on some tested scene; INCONCLUSIVE '
          'otherwise',
    'V2_V3': 'sphere (V2) / lens (V3), matched estimand, R3 over R1: SUPPORTED = loss present, meaningful improvement and resolution; '
             'CONDITIONALLY_SUPPORTED = loss present and partial recovery; NOT_SUPPORTED = loss present and no meaningful improvement '
             'established; INCONCLUSIVE = otherwise or a stop condition of the scene; NOT_TESTED = the scene was not tested (lens: '
             'geometry correspondence stop)',
    'V4': 'frozen learned response utility: per tested scene and seed, eps of R4_s against R3 (R3 as the reference; independent halves '
          'on both sides) on the matched estimand. SUPPORTED: ADEQUATE for every (scene, seed); NOT_SUPPORTED: some scene with both '
          'seeds INADEQUATE; CONDITIONALLY_SUPPORTED: otherwise with at least one seed ADEQUATE on every tested scene; INCONCLUSIVE '
          'otherwise',
    'V5': 'actual HIGH transport information preservation: R4 (both seeds) against R0 on the matched estimand plus the matched-family '
          'coverage of the historical class HIGH on the loss ROI. SUPPORTED: every tested scene with both seeds ADEQUATE and coverage '
          '>= 0.9; CONDITIONALLY_SUPPORTED: every tested scene with at least one seed ADEQUATE (coverage < 0.9 or one seed not '
          'ADEQUATE); NOT_SUPPORTED: some tested scene with both seeds INADEQUATE; INCONCLUSIVE otherwise',
    'realisations': 'R3 / R4 halves: independent map photons (maps seed, half h) and camera samples (readout seed, half h); the '
                    'sphere RoomStateTex (WL130A mechanism, M_PER_CELL 64) is ONE realisation per workload shared by both halves, so '
                    'its Monte Carlo error is part of the arm\'s realised state and counts in eps (conservative against R3 / R4). B0 '
                    'and B4 share the map stream by design; on the lens (FIX, no room state) B0 equals R3, so the SC2 B0 energy '
                    'check there is R3\'s own energy agreement with R0.',
    'stops': {
        'SC1_reference_precision': 'exact-probe contract on the loss ROI fails: R0 (c1_ref + c2_ref) against the camera pass\'s own R1 '
                                   'HIGH class-1 + class-2 buckets, historical estimator, not ADEQUATE or |energy ratio - 1| > 0.03',
        'SC2_estimand_alignment': 'the family complement identity fails (max |ref - (m_ref + x_ref)| > 1e-4 max |ref|) or the B0 '
                                  'forward maps disagree with the backward R0 matched estimand on the ROI energy by more than 10 %',
        'SC3_path_support': 'matched-family coverage of the historical class HIGH on the loss ROI < 0.05 (the matched family is '
                            'essentially absent); any coverage below 1 is otherwise reported as a coverage gap (V5)',
        'SC4_geometry': 'pixel-centre geometry of the WL130 scene vs the historical Mitsuba scene on the loss ROI: p95 displacement > '
                        'HB_R (7.8125 mm) or > 2 % of ROI pixels present in only one of the two (sphere: first-hit points; lens: '
                        'forced-refraction floor landing points, tracer_b.through_floor on the PLY); for the lens this is the '
                        '"new optical-domain architecture needed" stop -> NOT_TESTED',
        'SC5_training': 'a frozen checkpoint hash differs from the WL130 stageT record or the WL130 nets change during the run'},
}


# ------------------------------------------------------------------------------------------------ loading
def load_probe(wl, root=None, prefix='pr', view=None):
    d = Path(root) if root else CM.OUT / 'probe'
    fs = [d / (f'{prefix}_{wl}_s{k}.npz' if view is None else f'{prefix}_{wl}_{view}_s{k}.npz') for k in (0, 1)]
    zs = [np.load(f) for f in fs]
    cfg = json.loads(str(zs[0]['cfg']))
    th = zs[0]['through'] if np.isfinite(zs[0]['through']).any() else None
    R = CB.rois(zs[0]['cls'], zs[0]['P'], cfg, th)
    names = [str(x) for x in zs[0]['probe_names']]
    keep = [int(x) for x in zs[0]['dec_keep']]; lbk = [int(x) for x in zs[0]['launch_blk_buckets']]
    sp = [float(z['spp']) for z in zs]
    return {'wl': wl, 'cfg': cfg, 'rois': R, 'names': names, 'cls': zs[0]['cls'], 'P': zs[0]['P'], 'through': th,
            'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
            'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1))
                     for i, n in enumerate(names)} for z in zs],
            'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
            'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
            'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs],
            'time': [float(z['s']) for z in zs], 'probe_s': [dict(zip(names, z['probe_s'].tolist())) for z in zs],
            'n_reads': [z['n_reads'].tolist() for z in zs]}


def load_stack(wl):
    z = np.load(CM.OUT / 'stack' / f'img_{wl}.npz')
    # lens: the matched class-1 FIXO estimand counts every camera sample of the pixel; M holds the lens-first samples (camera chain
    # -> OPT1 FIX) and MO2 the room-first samples (OPT2 FIX at the camera's event-2 room vertex, its own camera samples), so the arm
    # image is M + MO2 (an unbiased sum of the two disjoint sample classes). Sphere: M (OPT1 BOUNCE) alone.
    lens = scene_of_wl(wl) == 'lens'
    out = {a: [z[f'M{h}_{arm}'].astype(np.float64) + (z[f'MO2{h}_{arm}'].astype(np.float64) if lens else 0.0) for h in (0, 1)]
           for a, arm in CUR.items()}
    extra = {}
    for k in z.files:
        if k.startswith(('MR', 'MO2')):
            extra[k] = z[k].astype(np.float64)
    pg = np.load(CM.OUT / 'stack' / f'pixgeom_{wl}.npz')
    return out, extra, {k: pg[k] for k in pg.files}


def scene_of_wl(wl):
    return CM.scene_of(wl)


def mcls(wl):
    return 'c2' if wl[0] == 'S' else 'c1'


def hnames(wl, est, arm):
    if est == 'high':
        return [f'c1_{arm}', f'c2_{arm}']
    if est == 'cls':
        return [f'{mcls(wl)}_{arm}']
    if est == 'match':
        return [f'{mcls(wl)}m_{arm}']
    if est == 'comp':
        return [f'{mcls(wl)}x_{arm}']
    raise KeyError(est)


def himg(V, est, arm, k):
    return sum(V['img'][k][n] for n in hnames(V['wl'], est, arm))


def hblk(V, est, arm, k):
    return sum(V['blk'][k][n] for n in hnames(V['wl'], est, arm))


def roi_of(V, scene):
    return V['rois'][CM.LOSS_ROI[scene]]


# ------------------------------------------------------------------------------------------------ metrics
def row(r):
    keys = ('eps', 'se', 'verdict', 'se_kind', 'blocks', 'blocks_full', 'n_eff', 'n_launch', 'signed_sq', 'energy_ratio', 'energy_se',
            'eps_masked', 'se_bootstrap')
    return {k: r.get(k) for k in keys if k in r}


def hist_metric(Vs, scene, est, arm, ref='ref'):
    """Historical estimator (analyzeD_b.metric): arm and reference on the same camera paths."""
    lp, ip = [], []
    for V in Vs:
        m = roi_of(V, scene)
        if m.sum() < 64:
            continue
        lp.append(AD.lpart(m, [hblk(V, est, arm, k) for k in (0, 1)], [hblk(V, est, ref, k) for k in (0, 1)]))
        ip.append(AD.ipart(m, [himg(V, est, arm, k) for k in (0, 1)], [himg(V, est, ref, k) for k in (0, 1)]))
    return row(AD.judge(AD.metric(lp, ip))) if lp else None


def boot(parts):
    """parts: [(mask, [x0, x1], [h0, h1])] -> judged bootstrap row (analyzeD_b.boot_parts)."""
    return row(AD.judge(AD.boot_parts([AD.ipart(m, x, h) for m, x, h in parts])))


def arm_imgs(V, S_, est, a):
    if a in HIST:
        return [himg(V, est, HIST[a], k) for k in (0, 1)]
    assert est == 'match'
    return S_[a]


def boot_arm(Vs, Ss, scene, est, a, ref='R0'):
    return boot([(roi_of(V, scene), arm_imgs(V, S_, est, a), arm_imgs(V, S_, est, ref)) for V, S_ in zip(Vs, Ss)])


def l1_bias(Vs, Ss, scene, a, ref='R0'):
    """WL130A-style pooled relative L1 bias (a different estimand): L1 of the mean difference, minus the split-half noise in quadrature,
    over the ROI pixels (luminance-free: RGB summed), pooled over workloads."""
    L1n = nz = den = 0.0
    for V, S_ in zip(Vs, Ss):
        m = roi_of(V, scene)
        x = arm_imgs(V, S_, 'match', a); h = arm_imgs(V, S_, 'match', ref)
        d0 = (x[0] - h[0])[m].sum(-1); d1 = (x[1] - h[1])[m].sum(-1)
        L1n += np.abs((d0 + d1) / 2).sum(); nz += np.abs(d0 - d1).sum() / 2; den += np.abs((h[0] + h[1]) / 2)[m].sum()
    L1 = L1n / den; noise = nz / den
    return {'L1': L1, 'noise': noise, 'bias': math.sqrt(max(L1 * L1 - noise * noise, 0.0))}


def diff(rx, ry):
    """delta = e(X) - e(Y) with se_delta = hypot(se_X, se_Y)."""
    if rx is None or ry is None or not all(np.isfinite([rx['eps'], ry['eps'], rx['se'], ry['se']])):
        return None
    d = rx['eps'] - ry['eps']; se = math.hypot(rx['se'], ry['se'])
    return {'delta': d, 'se': se, 'ci95': [d - 1.96 * se, d + 1.96 * se], 'meaningful': bool(d >= TOL and d - 1.96 * se > 0),
            'no_meaningful': bool(d + 1.96 * se < TOL)}


# ------------------------------------------------------------------------------------------------ footprint / structure
def footprint(Vs, Ss, scene, arms):
    """Per workload and arm (mean of the two realisations, RGB summed, loss ROI): integrated energy ratio, centroid shift (mm, world
    coordinates of the pixel's floor point: the first-hit point (sphere) / the through-lens landing point of the mesh (lens)), r50
    and second-moment radius (mm, about the arm's own centroid), robust peak ratio (max 8 x 8 block mean), block-mean Pearson
    correlation with R0 (shape) and the radial profile about the R0 centroid (2 cm rings, energy per ring)."""
    out = {}
    for V, S_ in zip(Vs, Ss):
        m = roi_of(V, scene)
        W = V['P'] if scene == 'sphere' else V['through']
        xz = np.stack([W[..., 0], W[..., 2]], -1)
        ok = m & np.isfinite(xz).all(-1)
        ref = sum(arm_imgs(V, S_, 'match', 'R0')).sum(-1) / 2
        fr = {}
        cR = None
        for a in arms:
            x = sum(arm_imgs(V, S_, 'match', a)).sum(-1) / 2
            w = np.clip(x[ok], 0, None); p = xz[ok]
            E = float(x[m].sum()); c = (w[:, None] * p).sum(0) / max(w.sum(), 1e-300)
            if a == 'R0':
                cR = c
            r = np.linalg.norm(p - c, axis=1); o = np.argsort(r); cw = np.cumsum(w[o]) / max(w.sum(), 1e-300)
            r50 = float(r[o][np.searchsorted(cw, 0.5)]) if len(r) else float('nan')
            rms = float(math.sqrt((w * r * r).sum() / max(w.sum(), 1e-300)))
            a_b, wt, _ = SB.blocks(np.where(m, x, 0.0), m); h_b, _, _ = SB.blocks(np.where(m, ref, 0.0), m)
            fr[a] = {'energy': E, 'centroid_xz': c.tolist(), 'r50_mm': 1e3 * r50, 'rms_mm': 1e3 * rms, 'peak_block': float(a_b.max()) if len(a_b) else None,
                     'shape_corr_blocks': float(np.corrcoef(a_b, h_b)[0, 1]) if len(a_b) > 2 else None}
        rr = np.linalg.norm(xz[ok] - cR, axis=1)
        edges = np.arange(0, 0.42, 0.02)
        for a in arms:
            x = sum(arm_imgs(V, S_, 'match', a)).sum(-1) / 2
            fr[a]['radial_energy'] = np.histogram(rr, edges, weights=x[ok])[0].tolist()
        R0 = fr['R0']
        for a in arms:
            f = fr[a]
            f['energy_ratio'] = f['energy'] / max(R0['energy'], 1e-300)
            f['centroid_shift_mm'] = 1e3 * float(np.linalg.norm(np.asarray(f['centroid_xz']) - np.asarray(R0['centroid_xz'])))
            f['r50_ratio'] = f['r50_mm'] / max(R0['r50_mm'], 1e-300)
            f['peak_ratio'] = (f['peak_block'] / R0['peak_block']) if f['peak_block'] and R0['peak_block'] else None
        out[V['wl']] = {'arms': fr, 'radial_edges_m': edges.tolist()}
    return out


# ------------------------------------------------------------------------------------------------ checks
def contract(Vs, scene):
    """Exact-probe contract (SC1): R0 (c1_ref + c2_ref) against the camera pass's own R1 HIGH class-1 + class-2 buckets."""
    b1, b2 = 2 + 6 * 6 + 3, 2 + 6 * 6 + 4
    lp, ip = [], []
    for V in Vs:
        m = roi_of(V, scene)
        xb = [hblk(V, 'high', 'ref', k) for k in (0, 1)]; xi = [himg(V, 'high', 'ref', k) for k in (0, 1)]
        hb = [V['camblk'][k][b1] + V['camblk'][k][b2] for k in (0, 1)]; hi = [V['cam'][k][b1] + V['cam'][k][b2] for k in (0, 1)]
        lp.append(AD.lpart(m, xb, hb)); ip.append(AD.ipart(m, xi, hi))
    r = row(AD.judge(AD.metric(lp, ip)))
    r['ok'] = bool(r['verdict'] == 'ADEQUATE' and abs(r['energy_ratio'] - 1) <= 0.03)
    return r


def complement(Vs):
    worst = 0.0
    for V in Vs:
        for k in (0, 1):
            ref = himg(V, 'cls', 'ref', k); s = himg(V, 'match', 'ref', k) + himg(V, 'comp', 'ref', k)
            worst = max(worst, float(np.abs(ref - s).max() / max(np.abs(ref).max(), 1e-300)))
    return {'max_rel': worst, 'ok': worst <= 1e-4}


def coverage(Vs, scene):
    num = den = 0.0
    for V in Vs:
        m = roi_of(V, scene)
        for k in (0, 1):
            num += himg(V, 'match', 'ref', k)[m].sum()
            den += himg(V, 'cls', 'ref', k)[m].sum()
    return num / max(den, 1e-300)


def sc5_ok(wls):
    """Frozen checkpoints: every maps / readout record of the scene reports nets_unchanged and the WL130 stageT sha256."""
    rec = json.loads((CM.REPO / 'results' / 'mch130' / 'stageT' / 'stageT.json').read_text())['materials']['SMOOTH']
    want = {str(k): v['checkpoint_sha256'] for k, v in rec.items() if isinstance(v, dict)}
    ok = True
    for wl in wls:
        for kind in ('maps', 'readout'):
            r = json.loads((CM.OUT / 'stack' / f'{kind}_{wl}.json').read_text())
            ok &= bool(r.get('nets_unchanged')) and all(r['nets'][k]['sha256'] == want.get(k) for k in r['nets'])
    return ok


def b0_alignment(Vs, Ss, scene):
    e0 = sum(sum(S_['B0'][h][roi_of(V, scene)].sum() for h in (0, 1)) for V, S_ in zip(Vs, Ss))
    er = sum(sum(himg(V, 'match', 'ref', k)[roi_of(V, scene)].sum() for k in (0, 1)) for V in Vs)
    return {'energy_ratio_B0_over_R0': e0 / max(er, 1e-300), 'ok': abs(e0 / max(er, 1e-300) - 1) <= 0.10}


def geometry(Vs, Gs, scene):
    """SC4: pixel-centre correspondence on the loss ROI (historical Mitsuba scene vs the WL130 torch scene)."""
    d, only, n = [], 0, 0
    for V, Gm in zip(Vs, Gs):
        m = roi_of(V, scene)
        if scene == 'sphere':
            a = V['P']; b = Gm['P']; okb = (Gm['cls'] == 1) & (Gm['face'] == 0)
            oka = m.copy()
        else:
            a = V['through']; b = Gm['through']
            oka = m & np.isfinite(a).all(-1); okb = np.isfinite(b).all(-1)
        both = oka & okb
        only += int((m & (oka ^ okb)).sum()); n += int(m.sum())
        d.append(np.linalg.norm((a - b)[both], axis=1))
    d = np.concatenate(d) if d else np.zeros(0)
    r = {'n_roi': n, 'only_one_frac': only / max(n, 1), 'p50_mm': 1e3 * float(np.percentile(d, 50)) if len(d) else None,
         'p95_mm': 1e3 * float(np.percentile(d, 95)) if len(d) else None, 'max_mm': 1e3 * float(d.max()) if len(d) else None}
    r['ok'] = bool(len(d) and r['p95_mm'] <= 1e3 * HB_R and r['only_one_frac'] <= 0.02)
    return r


def wl123a_values(wls):
    """V1 baseline: the historical estimator on the preserved WL123A Stage B npz (prB_<WL>_<VIEW>_s0/1) per workload."""
    out = {}
    for wl in wls:
        view = CM.WORKLOADS.get(wl)
        fs = [CM.HIST_ROOT / 'B' / f'prB_{wl}_{view}_s{k}.npz' for k in (0, 1)]
        if view is None or not all(f.exists() for f in fs):
            out[wl] = None
            continue
        V = load_probe(wl, CM.HIST_ROOT / 'B', 'prB', view)
        scene = CM.scene_of(wl)
        out[wl] = {a: hist_metric([V], scene, 'high', HIST[a]) for a in ('R1', 'R2')}
        out[wl]['c_R1'] = hist_metric([V], scene, 'cls', 'base')
    return out


# ------------------------------------------------------------------------------------------------ verdicts
def vstate(r):
    return None if r is None else r.get('verdict')


def main():
    pr = json.loads(CM.PROTOCOL.read_text()) if CM.PROTOCOL.exists() else {}
    rep = {'env': CM.env(), 'rules': RULES, 'scenes': {}}
    hist_ref = wl123a_values(sum(CM.scenes().values(), [])) if not CM.DEV_MODE else {}
    rep['wl123a_preserved'] = hist_ref
    tested = {}
    for scene, wls in CM.scenes().items():
        Vs = [load_probe(wl) for wl in wls]
        st = [load_stack(wl) for wl in wls]
        Ss = [s[0] for s in st]; Gs = [s[2] for s in st]
        sc = {'workloads': wls, 'roi': CM.LOSS_ROI[scene], 'roi_pixels': {V['wl']: int(roi_of(V, scene).sum()) for V in Vs}}
        # checks / stops
        sc['contract'] = contract(Vs, scene)
        sc['complement'] = complement(Vs)
        sc['coverage'] = coverage(Vs, scene)
        sc['b0_alignment'] = b0_alignment(Vs, Ss, scene)
        sc['geometry'] = geometry(Vs, Gs, scene)
        stops = {'SC1_reference_precision': not sc['contract']['ok'],
                 'SC2_estimand_alignment': not (sc['complement']['ok'] and sc['b0_alignment']['ok']),
                 'SC3_path_support': bool(sc['coverage'] < 0.05), 'SC4_geometry': not sc['geometry']['ok'], 'SC5_training': not sc5_ok(wls)}
        sc['stops'] = stops
        # historical estimand (V1): historical estimator, pooled and per workload
        sc['hist'] = {f'{est}:{a}': hist_metric(Vs, scene, est, HIST[a]) for est in ('high', 'cls', 'match') for a in ('R1', 'R2')}
        sc['hist_per_wl'] = {V['wl']: {f'high:{a}': hist_metric([V], scene, 'high', HIST[a]) for a in ('R1', 'R2')} for V in Vs}
        # matched estimand, primary estimator (bootstrap), every arm vs R0
        arms = ['R1', 'R2', 'R3', 'R4a', 'R4b', 'B0']
        sc['match'] = {a: boot_arm(Vs, Ss, scene, 'match', a) for a in arms}
        sc['match_hist_estimator'] = {a: hist_metric(Vs, scene, 'match', HIST[a]) for a in ('R1', 'R2')}
        sc['match_per_wl'] = {V['wl']: {a: boot_arm([V], [S_], scene, 'match', a) for a in arms} for V, S_ in zip(Vs, Ss)}
        sc['learned_vs_physical'] = {a: boot([(roi_of(V, scene), S_[a], S_['R3']) for V, S_ in zip(Vs, Ss)]) for a in ('R4a', 'R4b', 'B0')}
        sc['l1_bias_wl130a_style'] = {a: l1_bias(Vs, Ss, scene, a) for a in arms}
        sc['diffs'] = {'R1_minus_R3': diff(sc['match']['R1'], sc['match']['R3']),
                       'R1_minus_R4a': diff(sc['match']['R1'], sc['match']['R4a']), 'R1_minus_R4b': diff(sc['match']['R1'], sc['match']['R4b']),
                       'R4a_minus_R3': diff(sc['match']['R4a'], sc['match']['R3']), 'R4b_minus_R3': diff(sc['match']['R4b'], sc['match']['R3']),
                       'R3_minus_R2': diff(sc['match']['R3'], sc['match']['R2'])}
        sc['footprint'] = footprint(Vs, Ss, scene, ['R0', 'R1', 'R2', 'R3', 'R4a', 'R4b', 'B0'])
        if scene == 'sphere':
            sc['R_family_share_of_OPT1'] = {a: float(sum(sum(st_[1][f'MR{h}_{CUR[a]}'][roi_of(V, scene)].sum() for h in (0, 1)) for V, st_ in zip(Vs, st))
                                                     / max(sum(sum(S_[a][h][roi_of(V, scene)].sum() for h in (0, 1)) for V, S_ in zip(Vs, Ss)), 1e-300))
                                            for a in ('R3', 'B0')}
        sc['probe_exhaustion'] = {V['wl']: V['exh'] for V in Vs}
        rep['scenes'][scene] = sc
        tested[scene] = not stops['SC4_geometry']
    rep['verdicts'] = verdicts(rep, hist_ref, tested)
    CM.jd(rep, CM.OUT / 'analysis' / 'analysis130b.json')
    CM.jd(resources(), CM.OUT / 'analysis' / 'resources.json')
    return rep


def resources():
    """Compact descriptive runtime / memory (same machine; uncontended state recorded by the chain's nvidia-smi snapshots)."""
    r = {}
    for wl in sum(CM.scenes().values(), []):
        for k in (0, 1):
            z = np.load(CM.OUT / 'probe' / f'pr_{wl}_s{k}.npz')
            names = [str(x) for x in z['probe_names']]; ps = dict(zip(names, z['probe_s'].tolist()))
            r[f'{wl} s{k} historical camera pass (s)'] = round(float(z['s_camera']), 1)
            for a in ('ref', 'base', 'uni'):
                n = f'{mcls(wl)}m_{a}'
                r[f'{wl} s{k} probe {n} (s)'] = round(ps[n], 1)
        mj = json.loads((CM.OUT / 'stack' / f'maps_{wl}.json').read_text())
        r[f'{wl} maps {mj["kind"]} per arm (s, both halves, {mj["n_half"]} atoms / half)'] = {a: round(v, 1) for a, v in mj['arm_seconds'].items()}
        r[f'{wl} maps peak GPU (GB)'] = round(mj['peak_gpu_bytes'] / 2 ** 30, 2)
        rj = json.loads((CM.OUT / 'stack' / f'readout_{wl}.json').read_text())
        r[f'{wl} readout (s)'] = {k: round(v, 2) for k, v in rj['seconds'].items()}
        r[f'{wl} readout peak GPU (GB)'] = round(rj['peak_gpu_bytes'] / 2 ** 30, 2)
        mp = CM.OUT / 'stack' / f'maps_{wl}.pt'
        r[f'{wl} receiver-map state per arm (MB, irradiance float32 [bins, 3], one half)'] = round(4 * int(np.prod(torch_shape(mp)[1:])) / 1e6, 1) if mp.exists() else None
    return r


def torch_shape(p):
    import torch
    m = torch.load(p)
    return tuple(next(iter(m['arms'].values()))['E'].shape)


def verdicts(rep, hist_ref, tested):
    V = {}
    sc_ = rep['scenes']
    # V1
    st1 = {}
    for scene, sc in sc_.items():
        r = sc['hist'].get('high:R1')
        agree = []
        for wl, rr in sc['hist_per_wl'].items():
            old = (hist_ref.get(wl) or {}).get('R1')
            new = rr.get('high:R1')
            if old is None or new is None:
                agree.append(None); continue
            agree.append(bool(abs(new['eps'] - old['eps']) <= max(3 * math.hypot(new['se'], old['se']), 0.1 * old['eps'])))
        st1[scene] = {'verdict_R1': vstate(r), 'agreement': agree}
    vs = [s['verdict_R1'] for s in st1.values()]
    if all(v == 'INADEQUATE' for v in vs) and all(all(a is True for a in s['agreement']) for s in st1.values()):
        V['V1'] = 'SUPPORTED'
    elif all(v == 'INADEQUATE' for v in vs):
        V['V1'] = 'CONDITIONALLY_SUPPORTED'
    elif any(v == 'ADEQUATE' for v in vs):
        V['V1'] = 'NOT_SUPPORTED'
    else:
        V['V1'] = 'INCONCLUSIVE'
    V['V1_detail'] = st1
    # V2 / V3
    for key, scene in (('V2', 'sphere'), ('V3', 'lens')):
        sc = sc_.get(scene)
        if sc is None or (not tested.get(scene) and scene == 'lens'):
            V[key] = 'NOT_TESTED'; continue
        stop = any(v for k, v in sc['stops'].items())
        loss = vstate(sc['match']['R1']) == 'INADEQUATE'
        d = sc['diffs']['R1_minus_R3']
        res = vstate(sc['match']['R3']) == 'ADEQUATE'
        if stop or not loss or d is None:
            V[key] = 'INCONCLUSIVE'
        elif d['meaningful'] and res:
            V[key] = 'SUPPORTED'
        elif d['meaningful']:
            V[key] = 'CONDITIONALLY_SUPPORTED'
        elif d['no_meaningful']:
            V[key] = 'NOT_SUPPORTED'
        else:
            V[key] = 'INCONCLUSIVE'
        V[f'{key}_detail'] = {'stops': sc['stops'], 'loss_present': loss, 'resolution': res, 'diff': d}
    # V4 / V5
    sts = [s for s in sc_ if tested.get(s) and not any(sc_[s]['stops'].values())]
    if not sts:
        V['V4'] = V['V5'] = 'INCONCLUSIVE'
        return V
    lv = {s: [vstate(sc_[s]['learned_vs_physical'][a]) for a in ('R4a', 'R4b')] for s in sts}
    if all(v == 'ADEQUATE' for s in sts for v in lv[s]):
        V['V4'] = 'SUPPORTED'
    elif any(all(v == 'INADEQUATE' for v in lv[s]) for s in sts):
        V['V4'] = 'NOT_SUPPORTED'
    elif all(any(v == 'ADEQUATE' for v in lv[s]) for s in sts):
        V['V4'] = 'CONDITIONALLY_SUPPORTED'
    else:
        V['V4'] = 'INCONCLUSIVE'
    m5 = {s: [vstate(sc_[s]['match'][a]) for a in ('R4a', 'R4b')] for s in sts}
    cov = {s: sc_[s]['coverage'] for s in sts}
    if all(v == 'ADEQUATE' for s in sts for v in m5[s]) and all(c >= 0.9 for c in cov.values()):
        V['V5'] = 'SUPPORTED'
    elif any(all(v == 'INADEQUATE' for v in m5[s]) for s in sts):
        V['V5'] = 'NOT_SUPPORTED'
    elif all(any(v == 'ADEQUATE' for v in m5[s]) for s in sts):
        V['V5'] = 'CONDITIONALLY_SUPPORTED'
    else:
        V['V5'] = 'INCONCLUSIVE'
    V['V4_detail'] = lv; V['V5_detail'] = {'match': m5, 'coverage': cov, 'scenes_evaluated': sts,
                                           'scenes_excluded_by_stop': [s for s in sc_ if s not in sts]}
    return V


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['verdicts'], indent=1, default=str))
