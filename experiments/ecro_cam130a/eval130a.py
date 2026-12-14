"""WL130A analysis: frames per arm, regions, region-qualified linear-HDR RGB metrics, components vs the tagged reference, learned
attribution, absorption vs path length, superposition, frozen-weight edits. Usage: python eval130a.py -> analysis.json.

Frames (each from two independent halves h):
  B1_s     original WL130 frame  N_room + N_obj + OPT_room(C2_s)           (no EMIT, no camera-side excursion)
  B1_phys  original frame with the oracle maps  N_room + N_obj + OPT_room(B0)
  B2       corrected physical    N_room + OPT_room(B0) + EMIT + CAM(PhysK; receivers B0)
  B3_s     corrected learned     N_room + OPT_room(C2_s) + EMIT + CAM(LearnK_s; receivers C2_s)
  B4       attribution           N_room + OPT_room(B0) + EMIT + CAM(LearnK_13001; receivers B0)
Regions (arm-independent: camera-sample coverage of both halves, B0 room-first optical share):
  EMIT  emitter coverage >= 0.999          OBJ  domain coverage >= 0.999        REFR  OBJ, >= 99 % of T0 weight reaches the room,
  CAUSTIC  room coverage >= 0.999, outside the dilated emitter, OPT_B0 >= roi_frac (N_room + OPT_B0) (WL128 rule)
  SURR  other room pixels (outside the dilated emitter and the silhouette rings)
  rings: inner = OBJ within ring px of a non-OBJ pixel; outer = room pixels within ring px of any domain coverage
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_mch130'))
import common130 as CM  # noqa: E402

ARMS = ['B1_s13001', 'B1_s13002', 'B1_phys', 'B2', 'B3_s13001', 'B3_s13002', 'B4']
TAGS = ('R', 'T0', 'T1', 'T2p')
KINDS = ('emit', 'native', 'fix', 'bounce')
NK = len(KINDS)


def pool(x, k):
    if k == 1:
        return x
    r0, r1 = x.shape[0] // k, x.shape[1] // k
    return x[:r0 * k, :r1 * k].reshape(r0, k, r1, k, *x.shape[2:]).sum((1, 3))


def dilate(m, n):
    for _ in range(n):
        e = m.copy(); e[1:] |= m[:-1]; e[:-1] |= m[1:]; e[:, 1:] |= m[:, :-1]; e[:, :-1] |= m[:, 1:]; m = e
    return m


def load_view(path):
    z = np.load(path)
    return {k: z[k].astype(np.float64) for k in z.files}


def frames(z):
    """{arm: [F_h0, F_h1]} and separated outputs of B2 / B3 (mean of halves)."""
    def ropt(a, h):
        return z[f'OPT{h}_{a}_fix'].sum(2) + z[f'OPT{h}_{a}_bounce'].sum(2)
    F = {}
    for h in range(2):
        Nr = z[f'Nroom{h}'][..., 3, :]; No = z[f'Nobj{h}']; Em = z[f'EMIT{h}']
        for s in ('13001', '13002'):
            F.setdefault(f'B1_s{s}', []).append(Nr + No + ropt(f'C2_s{s}', h))
            F.setdefault(f'B3_s{s}', []).append(Nr + ropt(f'C2_s{s}', h) + Em + z[f'CAM{h}_B3_s{s}'].sum(2))
        F.setdefault('B1_phys', []).append(Nr + No + ropt('B0', h))
        F.setdefault('B2', []).append(Nr + ropt('B0', h) + Em + z[f'CAM{h}_B2'].sum(2))
        F.setdefault('B4', []).append(Nr + ropt('B0', h) + Em + z[f'CAM{h}_B4'].sum(2))
    return F


def separated(z, arm, src):
    """Separated outputs (mean of halves) of a corrected arm: brief Stage D list."""
    m = lambda key: (z[key.format(h=0)] + z[key.format(h=1)]) / 2
    cam = m('CAM{h}_' + arm)
    out = {'direct_emission': m('EMIT{h}'), 'native_LOW_e1e2': m('Nroom{h}')[..., 0, :] + m('Nroom{h}')[..., 1, :],
           'native_TAIL_e3plus': m('Nroom{h}')[..., 2, :],
           'camera_reflection_R': cam[..., 0:NK, :].sum(2), 'camera_transmission_T0': cam[..., NK:2 * NK, :].sum(2),
           'camera_internal_reflection_T1_T2p': cam[..., 2 * NK:4 * NK, :].sum(2),
           'external_receiver_room_first': m('OPT{h}_' + src + '_fix').sum(2), 'BOUNCE_room_first': m('OPT{h}_' + src + '_bounce').sum(2)}
    out['optical_HIGH'] = out['external_receiver_room_first'] + out['BOUNCE_room_first'] + cam.sum(2)
    out['complete_frame'] = out['direct_emission'] + m('Nroom{h}')[..., 3, :] + out['optical_HIGH']
    return out


def regions(z, rf, dil_emit=3, ring=2):
    cov = (z['cover0'] + z['cover1']) / 2                          # miss, domain, room, emitter
    emit = cov[..., 3] >= 0.999
    obj = cov[..., 1] >= 0.999
    room = cov[..., 2] >= 0.999
    near_emit = dilate(cov[..., 3] > 0, dil_emit)
    anydom = cov[..., 1] > 0
    inner = obj & dilate(~obj, ring)
    outer = room & dilate(anydom, ring)
    opt_b0 = sum((z[f'OPT{h}_B0_fix'] + z[f'OPT{h}_B0_bounce']).sum(2) for h in range(2)) / 2
    nr = (z['Nroom0'][..., 3, :] + z['Nroom1'][..., 3, :]) / 2
    o = opt_b0.sum(-1); nn = nr.sum(-1)
    caustic = room & ~near_emit & (o >= rf * (nn + o))
    surr = room & ~near_emit & ~caustic & ~outer
    refr = obj & ~inner & (z['t0_room_frac'] >= 0.99)
    return {'EMIT': emit, 'OBJ': obj, 'REFR': refr, 'CAUSTIC': caustic, 'SURR': surr, 'RING_IN': inner, 'RING_OUT': outer,
            'PURE_ROOM': room & ~dilate((cov[..., 1] > 0) | (cov[..., 3] > 0), 3)}


def img_metrics(Dh, Qh, mask, k=1):
    """stage128.img_metrics (relative L1 of the mean difference, halves noise, noise-corrected bias) on k x k pooled cells."""
    m = (pool(mask.astype(float), k) >= k * k - 1e-9) if k > 1 else mask
    if not m.any():
        return None
    D0, D1 = pool(Dh[0], k), pool(Dh[1], k)
    den = pool((Qh[0] + Qh[1]) / 2, k).sum(-1)[m].sum()
    L1 = float(np.abs((D0 + D1) / 2).sum(-1)[m].sum() / den)
    nz = float(np.abs(D0 - D1).sum(-1)[m].sum() / 2 / den)
    return {'relL1': L1, 'noise': nz, 'bias': math.sqrt(max(L1 * L1 - nz * nz, 0.0)), 'n_cells': int(m.sum())}


def chroma(Fh, Q0, Q1, mask, k, lit_frac):
    """Chromaticity L1 error on lit pooled cells and its noise floor. Lit cells depend on the reference only (Q luminance >= lit_frac x
    p99 within the region, both reference halves > 0); an arm cell with zero energy has chromaticity 0 (error = 1, counted). Floor =
    sqrt(f_ref^2 + f_arm^2), f_x = mean |ch(half 0) - ch(half 1)| / sqrt(2) on the same cells (noise of both the reference and the arm)."""
    m = (pool(mask.astype(float), k) >= k * k - 1e-9)
    if not m.any():
        return None
    A, B = pool(Q0, k), pool(Q1, k)
    F0, F1 = pool(Fh[0], k), pool(Fh[1], k)
    Fp, Qp = (F0 + F1) / 2, (A + B) / 2
    lum = Qp.mean(-1)
    thr = lit_frac * np.percentile(lum[m], 99)
    lit = m & (lum >= thr) & (A.sum(-1) > 0) & (B.sum(-1) > 0)
    if lit.sum() < 4:
        return None
    ch = lambda x: x[lit] / np.maximum(x[lit].sum(-1, keepdims=True), 1e-300) * (x[lit].sum(-1, keepdims=True) > 0)
    err = float(np.abs(ch(Fp) - ch(Qp)).sum(-1).mean())
    f_ref = float(np.abs(ch(A) - ch(B)).sum(-1).mean() / math.sqrt(2))
    f_arm = float(np.abs(ch(F0) - ch(F1)).sum(-1).mean() / math.sqrt(2))
    return {'chroma_L1': err, 'floor': math.sqrt(f_ref ** 2 + f_arm ** 2), 'floor_ref': f_ref, 'floor_arm': f_arm, 'n_lit': int(lit.sum()),
            'lit_threshold': float(thr)}


def channel_stats(Fh, Qh, mask, k=4):
    m = (pool(mask.astype(float), k) >= k * k - 1e-9) if k > 1 else mask
    if not m.any():
        return None
    F = (pool(Fh[0], k) + pool(Fh[1], k)) / 2; Q = (pool(Qh[0], k) + pool(Qh[1], k)) / 2
    out = {'energy_ratio': [], 'signed_bias': [], 'relL1': [], 'noise': [], 'bias': [], 'energy_ratio_noise': []}
    for c in range(3):
        q = Q[..., c][m].sum()
        f = F[..., c][m].sum()
        d0 = pool(Fh[0] - Qh[0], k)[..., c][m]; d1 = pool(Fh[1] - Qh[1], k)[..., c][m]
        L1 = float(np.abs((d0 + d1) / 2).sum() / max(q, 1e-300)); nz = float(np.abs(d0 - d1).sum() / 2 / max(q, 1e-300))
        out['energy_ratio'].append(float(f / max(q, 1e-300)))
        out['energy_ratio_noise'].append(float(abs(d0.sum() - d1.sum()) / 2 / max(q, 1e-300)))
        out['signed_bias'].append(float((f - q) / max(q, 1e-300)))
        out['relL1'].append(L1); out['noise'].append(nz); out['bias'].append(math.sqrt(max(L1 * L1 - nz * nz, 0.0)))
    return out


def grad_corr(F, Q0, Q1, mask):
    """Correspondence: correlation of gradient magnitudes (luminance) of the arm vs the reference inside mask, divided by the
    reference half-vs-half correlation (noise ceiling)."""
    def gm(x):
        l = x.mean(-1)
        gx = np.zeros_like(l); gy = np.zeros_like(l)
        gx[:, 1:-1] = l[:, 2:] - l[:, :-2]; gy[1:-1] = l[2:] - l[:-2]
        return np.hypot(gx, gy)
    m = mask & ~dilate(~mask, 1)
    if m.sum() < 16:
        return None
    a, b0, b1 = gm(F)[m], gm(Q0)[m], gm(Q1)[m]
    c = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    q = gm((Q0 + Q1) / 2)[m]
    ceil = c(b0, b1)
    return {'corr_arm_ref': c(a, q), 'corr_ref_halves': ceil, 'ratio': c(a, q) / max(ceil, 1e-12), 'n_px': int(m.sum())}


def ring_step(Fh, Qh, rg):
    """Boundary discontinuity: mean signed error on the inner and outer silhouette rings relative to the ring mean of Q."""
    out = {}
    for k in ('RING_IN', 'RING_OUT'):
        m = rg[k]
        if m.sum() < 8:
            out[k] = None; continue
        F = (Fh[0] + Fh[1]) / 2; Q = (Qh[0] + Qh[1]) / 2
        e = float((F - Q).sum(-1)[m].sum() / Q.sum(-1)[m].sum())
        nz = float(abs((Fh[0] - Qh[0]).sum(-1)[m].sum() - (Fh[1] - Qh[1]).sum(-1)[m].sum()) / 2 / Q.sum(-1)[m].sum())
        out[k] = {'signed_rel': e, 'noise': nz}
    return out


def view_metrics(z, pr):
    pe = pr['eval']
    rg = regions(z, pe['roi_frac'], pe['emit_dilate'], pe['ring_px'])
    F = frames(z)
    Qh = [z['Q0'], z['Q1']]
    out = {'regions_px': {k: int(v.sum()) for k, v in rg.items()}, 'arms': {}, 'components': {}, 'learned_attribution': {}}
    for a, Fh in F.items():
        D = [Fh[h] - Qh[h] for h in range(2)]
        ra = {}
        for rn in ('EMIT', 'OBJ', 'REFR', 'CAUSTIC', 'SURR'):
            if rg[rn].sum() < pe['min_region_px']:
                ra[rn] = None; continue
            ra[rn] = {'pool1': img_metrics(D, Qh, rg[rn], 1), 'pool4': img_metrics(D, Qh, rg[rn], 4),
                      'channels': channel_stats(Fh, Qh, rg[rn], 4),
                      'chroma': chroma(Fh, Qh[0], Qh[1], rg[rn], 4, pe['lit_frac']),
                      'residual_ref_minus_arm': float((((Qh[0] + Qh[1]) - (Fh[0] + Fh[1])) / 2).sum(-1)[rg[rn]].sum() / ((Qh[0] + Qh[1]) / 2).sum(-1)[rg[rn]].sum()),
                      'residual_noise': float(abs(D[0].sum(-1)[rg[rn]].sum() - D[1].sum(-1)[rg[rn]].sum()) / 2 / ((Qh[0] + Qh[1]) / 2).sum(-1)[rg[rn]].sum())}
        ra['WHOLE'] = {'pool4': img_metrics(D, Qh, np.ones(Qh[0].shape[:2], bool), 4), 'channels': channel_stats(Fh, Qh, np.ones(Qh[0].shape[:2], bool), 4)}
        if rg['REFR'].sum() >= pe['min_region_px']:
            ra['REFR_correspondence'] = grad_corr((Fh[0] + Fh[1]) / 2, Qh[0], Qh[1], rg['REFR'])
        ra['rings'] = ring_step(Fh, Qh, rg)
        out['arms'][a] = ra
    # components vs the tagged reference (OBJ)
    QD = [z['QD0'], z['QD1']]
    tagmap = {'R': ([0], [3]), 'T0': ([1], [4]), 'IR': ([2, 3], [5, 6])}
    for a in ('B2', 'B3_s13001', 'B3_s13002', 'B4'):
        ca = {}
        for tn, (ti, qi) in tagmap.items():
            Fh = [sum(z[f'CAM{h}_{a}'][..., t * NK:(t + 1) * NK, :].sum(2) for t in ti) for h in range(2)]
            Rh = [sum(QD[h][..., q, :] for q in qi) for h in range(2)]
            D = [Fh[h] - Rh[h] for h in range(2)]
            ca[tn] = {'pool4': img_metrics(D, Rh, rg['OBJ'], 4), 'channels': channel_stats(Fh, Rh, rg['OBJ'], 4)}
        out['components'][a] = ca
    # reference qualification: Mitsuba Q vs the independent tagged estimator (total) on OBJ / EMIT / whole
    Qt = [QD[h][..., 0, :] for h in range(2)]
    out['reference_qualification'] = {rn: {'pool4': img_metrics([Qt[h] - Qh[h] for h in range(2)], Qh, m, 4), 'channels': channel_stats(Qt, Qh, m, 4)}
                                      for rn, m in (('OBJ', rg['OBJ']), ('WHOLE', np.ones(Qh[0].shape[:2], bool))) if m.sum() >= pe['min_region_px']}
    out['reference_noise_OBJ_pool4'] = img_metrics([Qh[0] - Qh[1], Qh[1] - Qh[0]], Qh, rg['OBJ'], 4) if rg['OBJ'].sum() >= pe['min_region_px'] else None
    # learned attribution (paired differences relative to Q)
    for x, y, lab in (('B3_s13001', 'B2', 'learned_total_vs_physical'), ('B4', 'B2', 'learned_camera_excursion'),
                      ('B3_s13001', 'B4', 'learned_receiver_maps'), ('B3_s13002', 'B2', 'learned_total_vs_physical_s13002')):
        D = [F[x][h] - F[y][h] for h in range(2)]
        out['learned_attribution'][lab] = {rn: img_metrics(D, Qh, rg[rn], 4) for rn in ('OBJ', 'REFR', 'CAUSTIC', 'SURR') if rg[rn].sum() >= pe['min_region_px']}
    # preservation: corrected learned frame == original WL130 frame on pure room pixels
    pm = rg['PURE_ROOM']
    out['preservation_pure_room'] = {s: float(max(np.abs(F[f'B3_s{s}'][h] - F[f'B1_s{s}'][h])[pm].max() for h in range(2)) /
                                           max(float(np.abs(F[f'B1_s{s}'][0][pm]).max()), 1e-30)) for s in ('13001', '13002')}
    out['pure_room_px'] = int(pm.sum())
    return out, rg, F


# ------------------------------------------------------------------------------------------------ cross-scene analyses
def absorption(pr, root, tinted, clear, cam):
    """sigma_eff per channel from the T0 component ratio tinted / clear vs the T0 chord length (least squares through the origin)."""
    import stage130a as STA
    zt = load_view(root / tinted / f'images_{cam}.npz'); zc = load_view(root / clear / f'images_{cam}.npz')
    sig = STA.scenes(pr)[tinted].pl.dom.sigma_a.tolist()
    rg = regions(zt, pr['eval']['roi_frac'], pr['eval']['emit_dilate'], pr['eval']['ring_px'])
    k = 4
    m = pool((rg['OBJ'] & ~rg['RING_IN']).astype(float), k) >= k * k - 1e-9
    L = pool(zt['t0_len'], k) / (k * k)
    t0c = (zc['CAM0_B2'][..., NK:2 * NK, :] + zc['CAM1_B2'][..., NK:2 * NK, :]) / 2          # clear scene, physical arm, T0 kinds
    share = pool(t0c[..., 1, :].sum(-1), k) / np.maximum(pool(t0c.sum((2, 3)), k), 1e-300)
    m = m & (share >= pr['eval']['absorption_native_share_min'])
    out = {'sigma_true': sig, 'cells_after_native_share_rule': int(m.sum())}

    def fit(Tt, Tc):
        res = []
        for c in range(3):
            tc = Tc[..., c]; tt = Tt[..., c]
            if not m.any():
                res.append({'sigma_eff': None, 'rel_err': None, 'n_cells': 0, 'corr': None}); continue
            sel = m & (tc >= pr['eval']['absorption_min_frac'] * np.percentile(tc[m], 99)) & (tt > 0)
            if sel.sum() < 4:
                res.append({'sigma_eff': None, 'rel_err': None, 'n_cells': int(sel.sum()), 'corr': None}); continue
            x = L[sel]; y = -np.log(tt[sel] / tc[sel])
            s = float((x * y).sum() / max((x * x).sum(), 1e-300))
            res.append({'sigma_eff': s, 'rel_err': s / sig[c] - 1 if sig[c] > 0 else None, 'n_cells': int(sel.sum()),
                        'corr': float(np.corrcoef(x, y)[0, 1]) if sel.sum() > 3 else None})
        return res
    QDt = pool((zt['QD0'][..., 4, :] + zt['QD1'][..., 4, :]) / 2, k); QDc = pool((zc['QD0'][..., 4, :] + zc['QD1'][..., 4, :]) / 2, k)
    out['reference_QD_T0'] = fit(QDt, QDc)
    for a in ('B2', 'B3_s13001', 'B3_s13002'):
        Ft = pool((zt[f'CAM0_{a}'][..., NK:2 * NK, :] + zt[f'CAM1_{a}'][..., NK:2 * NK, :]).sum(2) / 2, k)
        Fc = pool((zc[f'CAM0_{a}'][..., NK:2 * NK, :] + zc[f'CAM1_{a}'][..., NK:2 * NK, :]).sum(2) / 2, k)
        out[a] = fit(Ft, Fc)
    return out


def superposition(pr, root, cam):
    import scene130a as SC
    a, b = SC.E3_MIX['a'], SC.E3_MIX['b']
    z1 = load_view(root / 'E3_L1' / f'images_{cam}.npz'); z2 = load_view(root / 'E3_L2' / f'images_{cam}.npz'); zm = load_view(root / 'E3_MIX' / f'images_{cam}.npz')
    F1, F2, Fm = frames(z1), frames(z2), frames(zm)
    Qm = [zm['Q0'], zm['Q1']]
    Qs = [a * z1[f'Q{h}'] + b * z2[f'Q{h}'] for h in range(2)]
    rg = regions(zm, pr['eval']['roi_frac'], pr['eval']['emit_dilate'], pr['eval']['ring_px'])
    whole = np.ones(Qm[0].shape[:2], bool)
    out = {'a': a, 'b': b, 'reference_linearity': {rn: img_metrics([Qs[h] - Qm[h] for h in range(2)], Qm, m, 4) for rn, m in (('WHOLE', whole), ('OBJ', rg['OBJ']))}}
    for arm in ('B2', 'B3_s13001', 'B3_s13002'):
        Fs = [a * F1[arm][h] + b * F2[arm][h] for h in range(2)]
        out[arm] = {}
        for rn, m in (('WHOLE', whole), ('OBJ', rg['OBJ']), ('CAUSTIC', rg['CAUSTIC'])):
            out[arm][rn] = {'superposed_vs_ref': img_metrics([Fs[h] - Qm[h] for h in range(2)], Qm, m, 4),
                            'direct_vs_ref': img_metrics([Fm[arm][h] - Qm[h] for h in range(2)], Qm, m, 4),
                            'superposed_vs_direct': img_metrics([Fs[h] - Fm[arm][h] for h in range(2)], Qm, m, 4),
                            'channels_superposed': channel_stats(Fs, Qm, m, 4)}
    return out


def edit(pr, root, t0, t1, cam):
    """Frozen-weight edit: reference T1, frozen learned / physical at T1, stale (T0 frame) vs T1; changed region split into the
    camera-visible object (domain coverage at T0 or T1) and stationary receivers."""
    z0 = load_view(root / t0 / f'images_{cam}.npz'); z1 = load_view(root / t1 / f'images_{cam}.npz')
    F0, F1 = frames(z0), frames(z1)
    Q0 = [z0['Q0'], z0['Q1']]; Q1 = [z1['Q0'], z1['Q1']]
    k = 4
    dq = np.abs(pool((Q1[0] + Q1[1]) / 2 - (Q0[0] + Q0[1]) / 2, k)).sum(-1)
    nz = (np.abs(pool(Q1[0] - Q1[1], k)) + np.abs(pool(Q0[0] - Q0[1], k))).sum(-1) / 2
    q1 = pool((Q1[0] + Q1[1]) / 2, k).sum(-1)
    chg = (dq > pr['eval']['edit_noise_k'] * nz) & (dq > pr['eval']['edit_min_rel'] * q1)
    chg = np.repeat(np.repeat(chg, k, 0), k, 1)
    cov0 = (z0['cover0'] + z0['cover1']) / 2; cov1 = (z1['cover0'] + z1['cover1']) / 2
    objany = (cov0[..., 1] > 0) | (cov1[..., 1] > 0)
    emany = dilate((cov0[..., 3] > 0) | (cov1[..., 3] > 0), pr['eval']['emit_dilate'])
    regs = {'CHANGED_OBJECT': chg & objany & ~emany, 'CHANGED_RECEIVERS': chg & ~objany & ~emany}
    out = {'changed_px': {k_: int(v.sum()) for k_, v in regs.items()}}
    for rn, m in regs.items():
        if m.sum() < pr['eval']['min_region_px']:
            out[rn] = None; continue
        r = {}
        for arm in ('B2', 'B3_s13001', 'B3_s13002'):
            r[arm] = {'T1': img_metrics([F1[arm][h] - Q1[h] for h in range(2)], Q1, m, k),
                      'stale_T0_frame': img_metrics([F0[arm][h] - Q1[h] for h in range(2)], Q1, m, k),
                      'T0_same_region': img_metrics([F0[arm][h] - Q0[h] for h in range(2)], Q0, m, k),
                      'T1_channels': channel_stats(F1[arm], Q1, m, k)}
        r['original_WL130_B1_T1'] = img_metrics([F1['B1_s13001'][h] - Q1[h] for h in range(2)], Q1, m, k)
        out[rn] = r
    return out


def main():
    import stage130a as STA
    pr = STA.protocol()
    root = STA.OUT / 'scenes'
    res = {'env': STA.env(), 'views': {}, 'absorption': {}, 'superposition': {}, 'edits': {}}
    for sc in sorted(p.name for p in root.iterdir() if p.is_dir()):
        for cam in pr['render']['views']:
            f = root / sc / f'images_{cam}.npz'
            if f.exists():
                z = load_view(f)
                res['views'][f'{sc}:{cam}'] = view_metrics(z, pr)[0]
                print(sc, cam, flush=True)
    for cam in pr['render']['views']:
        for tinted, clear in pr['eval']['absorption_pairs']:
            if (root / tinted / f'images_{cam}.npz').exists() and (root / clear / f'images_{cam}.npz').exists():
                res['absorption'][f'{tinted}/{clear}:{cam}'] = absorption(pr, root, tinted, clear, cam)
        if all((root / s / f'images_{cam}.npz').exists() for s in ('E3_L1', 'E3_L2', 'E3_MIX')):
            res['superposition'][cam] = superposition(pr, root, cam)
        for t0, t1 in pr['eval']['edit_pairs']:
            if (root / t0 / f'images_{cam}.npz').exists() and (root / t1 / f'images_{cam}.npz').exists():
                res['edits'][f'{t1}:{cam}'] = edit(pr, root, t0, t1, cam)
    CM.jd(res, STA.OUT / 'analysis.json')


if __name__ == '__main__':
    main()
