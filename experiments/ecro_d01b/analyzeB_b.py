"""WL119B (D01B) Stage B analysis: lens diagnostic fixture (CPU).
  python analyzeB_b.py ROOT     -> ROOT/B/stageB.json
Frozen rules: protocol/d01b.json stage_B.
  1 photon maps (Mitsuba light tracing, tracer_b.floor_photons, 4 replicas) vs the independent exact-geometry numpy trace
    (lens_analytic_b.py, 4 replicas), map to map on the same 1 x 1 m window (lens_analytic_b.map_metrics applied to both): focal
    centroid, r50 / r80, through-lens power, concentration in the r50 disc vs the analytic no-lens field, shadow-annulus deficit;
    the empty-room direct map (N) vs the analytic no-lens field.
  2 camera check at VCL: per 8 x 8 block of floor pixels inside the window, the camera's RdtA event-1 radiance (REACH + UNREACH; all
    delta interactions on the dielectric free, so lens-mediated direct light is event 1) vs (albedo / pi) x the photon irradiance at
    the pixels' floor points (bilinear); pooled relative difference and per-block exceedances. Per-block SEs: the camera from the
    variance of its own launches; the photon prediction from the variance model var = c_p x mean (photon counts), with c_p the MEAN
    over the blocks with a positive prediction of the per-block ratio replica variance (ddof 1) / replica-mean prediction (each ratio
    has nR - 1 = 3 degrees of freedom; the median of such ratios is biased low, the chi-square(3) / 3 median being 0.789 of its mean,
    so the median is only reported, beside its chi-square-corrected value and the pooled sum(var) / sum(mean)).
  3 descriptive: index-matched / opaque / plate controls, the rigid edit (centroid shift vs the analytic shift), Stage A per-rule
    LOW / HIGH shares in the focal / annulus ROIs, secondary illumination: R1 HIGH on the walls / ceiling at V0 for LZ, LZ_O and N on
    the SAME pixels (the LZ pose's ROIs; N reads its 'LZ:walls' / 'LZ:ceiling' rows, stageA_b.roi_masks), as the share of the ROI's
    radiance and as radiance (stageA 'HIGH_radiance'), with the differences LZ - N, LZ_O - N and LZ - LZ_O (independent renders: SEs
    in quadrature)."""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402
import stats_b as SB  # noqa: E402

TOL = {'centroid_abs_m': 0.002, 'radius_rel': 0.02, 'power_rel': 0.01, 'concentration_rel': 0.03, 'annulus_rel': 0.03, 'nolens_rel': 0.01,
       'sig': 2.0, 'cam_pooled_rel': 0.02, 'cam_block_z': 3.0, 'cam_block_frac': 0.01, 'cam_block_rel': 0.02}
FIXES = ['LZ', 'LZ_O', 'LZ_M', 'LZ_P', 'LZ_moved', 'N']


def load_maps(root, fix):
    zs = sorted((root / 'B').glob(f'photons_{fix}_s*.npz'))
    D = [np.load(z) for z in zs]
    grid = json.loads(str(D[0]['grid']))
    return np.stack([z['direct'] for z in D]).astype(np.float64), np.stack([z['object'] for z in D]).astype(np.float64), grid


def agree(m_vals, a_vals, tol_abs=None, tol_rel=None):
    """Mean +- replica SE of the Mitsuba and analytic metric; agreement |dm| <= tol + 2 SE (tol absolute or relative to the analytic)."""
    m = np.asarray(m_vals, np.float64); a = np.asarray(a_vals, np.float64)
    mm, am = float(m.mean()), float(a.mean())
    se = math.hypot(m.std(ddof=1) / math.sqrt(len(m)) if len(m) > 1 else 0.0, a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else 0.0)
    tol = tol_abs if tol_abs is not None else tol_rel * abs(am)
    return {'mitsuba': mm, 'analytic': am, 'diff': mm - am, 'rel_diff': (mm - am) / am if am else float('nan'), 'se': se,
            'tol': tol, 'ok': bool(abs(mm - am) <= tol + TOL['sig'] * se)}


def photon_vs_analytic(root, LA):
    out = {}
    for pose, fix in (('LZ', 'LZ'), ('LZ_moved', 'LZ_moved')):
        dm, om, grid = load_maps(root, fix)
        an = json.loads((root / 'B' / f'analytic_{pose}_ior1.5.json').read_text())
        foot = np.asarray(an['config']['chief_ray_foot_xz'], np.float64)
        assert grid == an['config']['grid'], 'grid mismatch'
        nol = LA.nolens_map(grid)
        mrows = [LA.map_metrics(dm[i], om[i], grid, foot, nolens=nol) for i in range(len(dm))]
        arows = an['summary']['map']
        res = {}
        for k, ta, tr in (('centroid_dist_from_foot', TOL['centroid_abs_m'], None), ('centroid_x', TOL['centroid_abs_m'], None),
                          ('centroid_z', TOL['centroid_abs_m'], None), ('r50', None, TOL['radius_rel']), ('r80', None, TOL['radius_rel']),
                          ('through_lens_power_W', None, TOL['power_rel']), ('concentration', None, TOL['concentration_rel']),
                          ('annulus_deficit_W', None, TOL['annulus_rel'])):
            res[k] = agree([r[k] for r in mrows], arows[k]['values'], ta, tr)
        res['qualified'] = bool(all(v['ok'] for v in res.values() if isinstance(v, dict)))
        out[pose] = res
    # the empty room: Mitsuba direct map vs the analytic no-lens field (window power)
    dn, on_, grid = load_maps(root, 'N')
    nol = LA.nolens_map(grid); A = grid['cell'] ** 2
    pw = [(dn[i] + on_[i]).sum() * A for i in range(len(dn))]
    out['N_window_power'] = agree(pw, [nol.sum() * A], None, TOL['nolens_rel'])
    out['qualified'] = bool(out['LZ']['qualified'] and out['LZ_moved']['qualified'] and out['N_window_power']['ok'])
    # rigid edit: centroid shift, Mitsuba vs analytic
    sh_m = np.array([out['LZ_moved'][k]['mitsuba'] - out['LZ'][k]['mitsuba'] for k in ('centroid_x', 'centroid_z')])
    sh_a = np.array([out['LZ_moved'][k]['analytic'] - out['LZ'][k]['analytic'] for k in ('centroid_x', 'centroid_z')])
    out['edit_centroid_shift'] = {'mitsuba': sh_m.tolist(), 'analytic': sh_a.tolist(), 'diff_m': float(np.hypot(*(sh_m - sh_a)))}
    return out


def controls(root, LA):
    """Descriptive: the index-matched (LZ_M), opaque (LZ_O) and plate (LZ_P) controls on the LZ window."""
    an = json.loads((root / 'B' / 'analytic_LZ_ior1.5.json').read_text())
    foot = np.asarray(an['config']['chief_ray_foot_xz'], np.float64)
    out = {}
    for fix in ('LZ_M', 'LZ_O', 'LZ_P'):
        dm, om, grid = load_maps(root, fix)
        nol = LA.nolens_map(grid)
        rows = []
        for i in range(len(dm)):
            if om[i].sum() > 0:
                rows.append(LA.map_metrics(dm[i], om[i], grid, foot, nolens=nol))
            else:
                A = grid['cell'] ** 2
                rows.append({'through_lens_power_W': 0.0, 'window_power_W': float(dm[i].sum() * A)})
        out[fix] = {k: {'mean': float(np.mean([r[k] for r in rows])), 'se': float(np.std([r[k] for r in rows], ddof=1) / math.sqrt(len(rows)))}
                    for k in rows[0] if all(isinstance(r.get(k), (int, float)) for r in rows)}
    an1 = root / 'B' / 'analytic_LZ_ior1.json'
    if an1.exists():
        out['analytic_index_matched'] = json.loads(an1.read_text())['summary']['map']
    return out


def camera_check(root, fix):
    """Camera RdtA event-1 radiance vs (albedo / pi) x photon irradiance at VCL floor pixels inside the photon window, per block."""
    import stageA_b as SA
    A = root / 'A'
    zs = [np.load(A / f'dec_{fix}_VCL_s{k}.npz') for k in (0, 1)]
    mz = np.load(A / f'masks_{fix}_VCL.npz') if (A / f'masks_{fix}_VCL.npz').exists() else np.load(A / f'masks_{SA.roi_source(fix, "VCL")}_VCL.npz')
    cls, P = mz['cls'], mz['P']
    dm, om, grid = load_maps(root, fix)
    E = dm + om                                                     # [rep, iz, ix] first-floor-hit irradiance (direct + lens-mediated)
    cx, cz = grid['centre_xz']; half = grid['half']; cell = grid['cell']; ng = grid['ng']
    fx = (P[..., 0] - (cx - half)) / cell - 0.5; fz = (P[..., 2] - (cz - half)) / cell - 0.5
    inw = (cls == 1) & (fx >= 0) & (fx <= ng - 1) & (fz >= 0) & (fz <= ng - 1)
    ix0 = np.clip(np.floor(fx).astype(int), 0, ng - 2); iz0 = np.clip(np.floor(fz).astype(int), 0, ng - 2)
    tx = np.clip(fx - ix0, 0, 1); tz = np.clip(fz - iz0, 0, 1)

    def interp(Em):
        return ((1 - tx) * (1 - tz) * Em[iz0, ix0] + tx * (1 - tz) * Em[iz0, ix0 + 1] + (1 - tx) * tz * Em[iz0 + 1, ix0] + tx * tz * Em[iz0 + 1, ix0 + 1])
    alb = float(np.sum(C.ALBEDO[0]))                                # RGB sum of the floor albedo (white light: equal channels)
    pred_rep = np.stack([alb / math.pi * interp(E[i]) for i in range(len(E))])        # [rep, H, W] (RGB-summed radiance)
    ok, cs = SB.block_ok(inw)
    full = cs >= 64                                                  # blocks entirely of in-window floor pixels
    ra = 2 + 5 * 6                                                   # RdtA buckets: REACH e1 = ra + 0, UNREACH e1 = ra + 3
    bb = [int(b) for b in zs[0]['blk_buckets']]
    i_re, i_un = bb.index(ra + 0), bb.index(ra + 3)
    cam_launch = []
    for z in zs:
        lb = SB.lum(z['launch_blk'])                                 # [L, nb, nbk]
        ls = np.asarray(z['launch_spp'], np.float64)
        for i in range(lb.shape[0]):
            cam_launch.append((lb[i, :, i_re] + lb[i, :, i_un]) / (ls[i] * 64.0))
    cam_launch = np.stack(cam_launch)[:, full]                        # per-launch block means (radiance)
    Hh, Ww = inw.shape
    pred_blocks = np.stack([p.reshape(Hh // 8, 8, Ww // 8, 8).mean((1, 3)).ravel()[full] for p in pred_rep])
    cam = cam_launch.mean(0); pred = pred_blocks.mean(0)
    nL = cam_launch.shape[0]; nR = len(pred_blocks)
    # per-block SEs: the camera from its own launches (64 launches at the frozen budget); the photon prediction from a variance model
    # shared by the blocks (photon counts: variance proportional to the block mean, var = c_p x mean), because a per-block variance from
    # nR = 4 replicas has only 3 degrees of freedom. c_p = MEAN over the blocks with a positive prediction of the per-block ratio
    # vp / pred (vp is an unbiased variance estimate, so the mean has no median bias); the median of these 3-dof ratios is biased low
    # (chi-square(3) / 3 median = 0.789 of the mean) and is only reported, with its chi-square-corrected value and the pooled
    # sum(vp) / sum(pred). Blocks without photons (pred = 0) carry no information on c_p.
    vp = pred_blocks.var(0, ddof=1); vc = cam_launch.var(0, ddof=1)
    pos = pred > 0
    rp = vp[pos] / pred[pos]
    c_p = float(np.mean(rp)) if pos.any() else float('nan')
    from scipy.stats import chi2
    chi2_med = float(chi2.median(nR - 1) / (nR - 1)) if nR > 1 else float('nan')
    c_p_median = float(np.median(rp)) if pos.any() else float('nan')
    c_c = float(np.median(vc / np.maximum(cam, 1e-30)))
    se_cam = np.sqrt(vc / nL); se_pred = np.sqrt(c_p * np.maximum(pred, 0) / nR)
    # a block exceeds iff its difference is beyond the map-discretisation allowance (2 % of the prediction: 5 mm photon cells vs ~2 mm
    # pixel footprints at the caustic edge) by more than 3 sigma
    z = (np.abs(cam - pred) - TOL['cam_block_rel'] * pred) / np.maximum(np.hypot(se_cam, se_pred), 1e-30)
    pooled = float(cam.sum() / max(pred.sum(), 1e-30) - 1)
    # pooled SE: launch jackknife (camera) + replica spread (prediction)
    tot_l = cam_launch.sum(1); jl = np.array([(tot_l.sum() - tot_l[i]) / (nL - 1) for i in range(nL)])
    se_c = math.sqrt((nL - 1) / nL * ((jl - jl.mean()) ** 2).sum()) / max(pred.sum(), 1e-30)
    se_p = float(pred_blocks.sum(1).std(ddof=1) / math.sqrt(len(pred_blocks)) * cam.sum() / max(pred.sum(), 1e-30) ** 2)
    se = math.hypot(se_c, se_p)
    from scipy.stats import binom
    nb = int(full.sum()); allowed = int(binom.ppf(0.95, nb, TOL['cam_block_frac'])) if nb else 0
    exc = int((z > TOL['cam_block_z']).sum())
    return {'blocks': nb, 'pooled_rel_diff': pooled, 'pooled_se': se, 'exceeding_blocks': exc, 'allowed_exceedances': allowed,
            'variance_model': {'photon_var_over_mean': c_p,
                               'photon_var_over_mean_method': ('mean over the blocks with a positive prediction of the per-block ratio '
                                                               f'replica variance (ddof 1) / replica-mean prediction ({nR} replicas, {nR - 1} '
                                                               'degrees of freedom per block); used for se_pred'),
                               'photon_var_over_mean_blocks': int(pos.sum()),
                               'photon_var_over_mean_median': c_p_median,
                               'photon_var_over_mean_median_chi2_corrected': (c_p_median / chi2_med if chi2_med > 0 else float('nan')),
                               'chi2_median_over_dof': chi2_med,
                               'photon_var_over_mean_pooled': float(vp[pos].sum() / pred[pos].sum()) if pos.any() else float('nan'),
                               'camera_var_over_mean': c_c,
                               'camera_var_over_mean_method': 'median over blocks of the launch variance / camera mean (descriptive; se_cam '
                                                              'uses each block\'s own launch variance)',
                               'launches': nL, 'photon_replicas': nR},
            'z_excess_quantiles_50_90_99': [float(np.quantile(z, q)) for q in (0.5, 0.9, 0.99)],
            'ok': bool(nb >= 20 and abs(pooled) <= TOL['cam_pooled_rel'] + TOL['sig'] * se and exc <= allowed)}


SEC_FIX = ('LZ', 'LZ_O', 'N')
SEC_ROIS = ('walls', 'ceiling')


def secondary_illumination(fv):
    """Secondary receiver illumination at V0 (descriptive): R1 HIGH on the walls / ceiling for the glass lens (LZ), the opaque lens
    (LZ_O) and the empty room (N), on the SAME pixels: LZ and LZ_O use the LZ pose's ROIs (common_b.ROI_SOURCE), and N reads its
    'LZ:walls' / 'LZ:ceiling' rows (stageA_b.roi_masks gives N the LZ pose's ROIs for exactly this comparison; N's own 'walls' come
    from the sphere pose S). Output keys stay 'walls' / 'ceiling'.
      share:    R1 HIGH share of the ROI's total radiance [value, launch-jackknife SE] (stageA R1 'HIGH');
      radiance: R1 HIGH radiance, the ROI mean (RGB sum) [value, SE] from stageA R1 'HIGH_radiance' (launch jackknife); for an older
                stageA.json without it, share x Q mean with SE None (the share and Q come from the same launches);
      contrasts: LZ - N, LZ_O - N, LZ - LZ_O of share and radiance (the fixture-views are independent renders: SEs in quadrature).
    Returns (share dict {fix: {roi: [v, se]}} (the historical 'secondary_illumination_V0' layout), detail dict)."""
    share, rad, read, src = {}, {}, {}, {}
    for fix in SEC_FIX:
        rows = (fv.get(f'{fix}_V0') or {}).get('rois') or {}
        for roi in SEC_ROIS:
            key = ('LZ:' if fix == 'N' else '') + roi
            x = rows.get(key)
            if x is None:
                continue
            share.setdefault(fix, {})[roi] = x['R1']['HIGH']
            read.setdefault(fix, {})[roi] = key
            if x['R1'].get('HIGH_radiance') is not None:
                rad.setdefault(fix, {})[roi] = list(x['R1']['HIGH_radiance'])
                src.setdefault(fix, {})[roi] = "stageA R1 HIGH_radiance (ROI mean, launch jackknife)"
            else:
                rad.setdefault(fix, {})[roi] = [x['R1']['HIGH'][0] * x['Q']['mean'], None]
                src.setdefault(fix, {})[roi] = 'R1 HIGH share x Q mean (older stageA.json; no SE)'

    def diff(d, a, b, roi):
        va, vb = (d.get(a) or {}).get(roi), (d.get(b) or {}).get(roi)
        if va is None or vb is None:
            return None
        se = math.hypot(va[1], vb[1]) if va[1] is not None and vb[1] is not None else None
        return [va[0] - vb[0], se]
    con = {roi: {f'{a}_minus_{b}': {'share': diff(share, a, b, roi), 'radiance': diff(rad, a, b, roi)}
                 for a, b in (('LZ', 'N'), ('LZ_O', 'N'), ('LZ', 'LZ_O'))} for roi in SEC_ROIS}
    detail = {'R1_HIGH_share': share, 'R1_HIGH_radiance': rad, 'radiance_source': src, 'stageA_rows_read': read, 'contrasts': con,
              'note': ('descriptive; same pixels for every fixture (the LZ pose ROIs; N via its LZ: rows); radiance = ROI-mean RGB-sum '
                       'radiance of R1 HIGH (camera events >= 3); shares divide by fixture-dependent ROI totals')}
    return share, detail


def main(root):
    root = Path(root)
    sys.argv = [sys.argv[0]]
    import lens_analytic_b as LA
    out = {'rules': TOL}
    out['photon_vs_analytic'] = photon_vs_analytic(root, LA)
    out['controls'] = controls(root, LA)
    out['camera_check_VCL'] = {fix: camera_check(root, fix) for fix in ('LZ', 'LZ_M', 'LZ_moved')}
    sa = json.loads((root / 'A' / 'stageA.json').read_text()) if (root / 'A' / 'stageA.json').exists() else None
    if sa:
        fv = sa['fixture_views']
        out['per_rule_focal_annulus_VCL'] = {fix: {roi: {rn: {'LOW': fv[f'{fix}_VCL']['rois'][roi][rn]['LOW'], 'HIGH': fv[f'{fix}_VCL']['rois'][roi][rn]['HIGH']}
                                                         for rn in ('R1', 'R1n', 'RdtT', 'RdtA')}
                                                   for roi in ('focal', 'annulus') if roi in fv[f'{fix}_VCL']['rois']}
                                             for fix in ('LZ', 'LZ_M', 'LZ_O', 'LZ_P') if f'{fix}_VCL' in fv}
        # R1 HIGH share per fixture (historical layout; N now on the LZ pose's pixels) and, beside it, the R1 HIGH radiance + contrasts
        out['secondary_illumination_V0'], out['secondary_illumination_V0_detail'] = secondary_illumination(fv)
    out['lens_references_qualified'] = bool(out['photon_vs_analytic']['qualified'] and out['camera_check_VCL']['LZ']['ok'])
    out['summary'] = {'lens_references_qualified': out['lens_references_qualified'],
                      'photon_vs_analytic_LZ': out['photon_vs_analytic']['LZ']['qualified'], 'photon_vs_analytic_LZ_moved': out['photon_vs_analytic']['LZ_moved']['qualified'],
                      'camera_check': {k: v['ok'] for k, v in out['camera_check_VCL'].items()}}
    (root / 'B').mkdir(exist_ok=True)
    tmp = root / 'B' / 'stageB.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, root / 'B' / 'stageB.json')
    print(json.dumps(out['summary']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
