"""WL118D Stage A2 oracle-fidelity attribution on BMW27 (CPU; frames118d outputs + WL118C Amendment 1 frames).

Quantities per camera (6) and pooled, luminance-free RGB sums (HDR):
  reference  halves h = 0..H-1 (ref_half_spp each): LOW = e1 + e2, HIGH = events 3-96, GI = e2 + HIGH
  readout    tables O512 (WL118C oracle, 2 x 256 spp), T_A, T_B (independent R/2 x oracle_spp each); camera halves q
             (same camera samples for every table): hl (HIGH readout), LOW = e1 + e2
Comparisons (X = readout, Rf = reference; split halves give the noise: for two independent halves X1, X2 of the mean X,
Var(X) ~ (X1 - X2)^2 / 4):
  C0  WL118C condition reproduced: O512 readout (Amendment 1, 2 x 256 camera spp) vs reference halves 0-1 (16,384 spp):
      HIGH rel L1 and bias
  C1  precision ladder of the raw HIGH comparison: (table, camera spp, reference spp) at increasing precision
  C2  noise-corrected systematic HIGH error at full precision: X1 = readout(T_A, camera halves 0..Q/2-1),
      X2 = readout(T_B, camera halves Q/2..Q-1) (independent in table AND camera samples), Rf1 / Rf2 = two disjoint groups
      of reference halves:  sys^2 = sum[(Xbar - Rbar)^2 - (X1 - X2)^2 / 4 - (R1 - R2)^2 / 4];  reported as a relative RMS
      (sqrt(sys^2 / sum Rbar^2)) at pixel level and after 4 x 4 and 16 x 16 pixel block averages, with the noise term it
      removed (the relative denominator is noise-corrected too: sum Rbar^2 - sum (R1 - R2)^2 / 4 estimates sum E[R]^2);
      bias = sum(Xbar - Rbar) / sum Rbar; bias_split_half_se (one pair, 1 degree of freedom) is descriptive only
  CG  group bias (the SE used by the rules): 8 fully independent pairs (group table G_g read out with its own camera samples,
      reference half h = g): d_g = sum_cams (X_g - R_g) / sum_cams Rbar_all; bias_group = mean d_g, SE = std(d_g, ddof 1) / sqrt 8
      (7 degrees of freedom), for HIGH, LOW and GI, pooled and per camera
      established: the removed noise variance is <= 25 % of the raw mean squared difference (the systematic part dominates
      the comparison); otherwise 'not established at this precision'
  C3  table-noise share: readout(O512) vs readout(T_A + T_B mean) with the same camera samples (table noise of a 512-spp table)
      and readout(T_A) vs readout(T_B) (table noise of an R/2 x oracle_spp table)
  C4  LOW estimator equivalence: readout LOW (all camera halves) vs reference LOW, noise-corrected as C2
  C5  GI (e2 + HIGH) noise-corrected as C2
  regions: the WL118C package crops (glossy paint, near-black shadow, wheel, headlight interior, floor, exhaust cavity)
  maps: per-camera |Xbar - Rbar| (HIGH) and the noise standard deviation sqrt((X1 - X2)^2 / 4 + (R1 - R2)^2 / 4) (npz for the
        package)

    python a2stat118d.py <frames118d_dir> <amd1_frames_dir> <out_json> <maps_npz>
"""
import json, sys
from pathlib import Path

import numpy as np

HIGHB = ('h', 'c7_12', 'c13_24', 'c25_48', 'c49_96')
CROPS = [(0, (150, 270, 440, 600), 'glossy paint, side'), (1, (230, 350, 80, 240), 'near-black: rear underbody shadow'),
         (2, (200, 320, 160, 320), 'wheel'), (4, (100, 220, 160, 320), 'headlight interior (reflective)'),
         (5, (240, 360, 380, 540), 'floor contact shadow'), (3, (160, 280, 120, 280), 'exhaust / wheel-arch cavity')]


def ref_half(p):
    z = np.load(p)
    d = {k: z[k].astype(np.float64) for k in z.files if k.startswith('ref_')}
    high = sum(d[f'ref_{b}'] for b in HIGHB if f'ref_{b}' in d)
    return {'LOW': d['ref_e1'] + d['ref_e2'], 'HIGH': high, 'GI': d['ref_e2'] + high}


def ro_half(p):
    z = np.load(p)
    return {'LOW': z['ecro_e1'].astype(np.float64) + z['ecro_e2'], 'HIGH': z['ecro_hl'].astype(np.float64),
            'GI': z['ecro_e2'].astype(np.float64) + z['ecro_hl']}


def block(x, k):
    if k == 1:
        return x
    H, W = x.shape[0] // k * k, x.shape[1] // k * k
    return x[:H, :W].reshape(H // k, k, W // k, k, -1).mean((1, 3))


def mean(L):
    return sum(L) / len(L)


def nc(X1, X2, R1, R2, k=1):
    """noise-corrected comparison of the means of (X1, X2) and (R1, R2); lists of per-camera arrays pooled."""
    s = dict(raw=0.0, nx=0.0, nr=0.0, ref2=0.0, sum_x=0.0, sum_r=0.0, absd=0.0, bias_h=[0.0, 0.0])
    for x1, x2, r1, r2 in zip(X1, X2, R1, R2):
        x1, x2, r1, r2 = (block(a, k) for a in (x1, x2, r1, r2))
        xb, rb = (x1 + x2) / 2, (r1 + r2) / 2
        s['raw'] += float(((xb - rb) ** 2).sum()); s['nx'] += float(((x1 - x2) ** 2).sum() / 4); s['nr'] += float(((r1 - r2) ** 2).sum() / 4)
        s['ref2'] += float((rb ** 2).sum()); s['sum_x'] += float(xb.sum()); s['sum_r'] += float(rb.sum()); s['absd'] += float(np.abs(xb - rb).sum())
        s['bias_h'][0] += float((x1 - r1).sum()); s['bias_h'][1] += float((x2 - r2).sum())
    noise = s['nx'] + s['nr']
    sysv = max(s['raw'] - noise, 0.0)
    ref2_nc = s['ref2'] - s['nr']
    bias = (s['sum_x'] - s['sum_r']) / max(s['sum_r'], 1e-300)
    se = abs(s['bias_h'][0] - s['bias_h'][1]) / 2 / max(s['sum_r'], 1e-300)
    return {'block': k, 'raw_rel_rmse': float(np.sqrt(s['raw'] / max(s['ref2'], 1e-300))), 'nc_sys_rel_rmse': float(np.sqrt(sysv / max(ref2_nc, 1e-300))),
            'noise_rel_rmse_removed': float(np.sqrt(noise / max(s['ref2'], 1e-300))), 'noise_share_of_raw_ms': noise / max(s['raw'], 1e-300),
            'established': bool(noise <= 0.25 * s['raw']), 'rel_l1_raw': s['absd'] / max(s['sum_r'], 1e-300),
            'bias_rel': bias, 'bias_split_half_se': se}


def main(fdir, amd1, out_json, maps_npz):
    fdir, amd1 = Path(fdir), Path(amd1)
    meta = json.loads((fdir / 'frames118d_meta.json').read_text())
    cams = meta['cameras']; H = meta['n_ref_halves']; Q = meta['cam_halves']; nc_ = len(cams)
    refs = [[ref_half(fdir / f'reference_cam{c:02d}_h{h}.npz') for h in range(H)] for c in range(nc_)]
    ro = {t: [[ro_half(fdir / f'readout_{t}_cam{c:02d}_q{q}.npz') for q in range(Q)] for c in range(nc_)] for t in ('O512', 'TA', 'TB')}
    amd = [[ro_half(amd1 / f'oracle_cam{c:02d}_h{h}.npz') for h in (0, 1)] for c in range(nc_)]
    NG = meta['n_groups']
    grp = [[ro_half(fdir / f'readout_G{g}_cam{c:02d}_q0.npz') for g in range(NG)] for c in range(nc_)]
    out = {'meta': meta, 'CG_group_bias': {}, 'C0_wl118c_condition': {}, 'C1_ladder': [], 'C2': {}, 'C3': {}, 'C4_LOW': {}, 'C5_GI': {}, 'regions': {}, 'per_camera': []}
    # C0: WL118C Amendment-1 condition
    for comp in ('HIGH', 'GI', 'LOW'):
        X = [mean([a[comp] for a in amd[c]]) for c in range(nc_)]; R = [mean([refs[c][h][comp] for h in (0, 1)]) for c in range(nc_)]
        sx, sr = sum(float(x.sum()) for x in X), sum(float(r.sum()) for r in R)
        out['C0_wl118c_condition'][comp] = {'rel_l1': sum(float(np.abs(x - r).sum()) for x, r in zip(X, R)) / sr, 'bias_rel': (sx - sr) / sr}
    # C1: raw HIGH comparison ladder (table, camera halves used, reference halves used)
    ladder = [('O512', 1, 2), ('O512', Q, 2), ('O512', Q, H), ('TA', Q, H), ('TAB', Q, H)]
    for tab, nq, nh in ladder:
        X = []
        for c in range(nc_):
            if tab == 'TAB':
                X.append(mean([(ro['TA'][c][q]['HIGH'] + ro['TB'][c][q]['HIGH']) / 2 for q in range(nq)]))
            else:
                X.append(mean([ro[tab][c][q]['HIGH'] for q in range(nq)]))
        R = [mean([refs[c][h]['HIGH'] for h in range(nh)]) for c in range(nc_)]
        sx, sr = sum(float(x.sum()) for x in X), sum(float(r.sum()) for r in R)
        out['C1_ladder'].append({'table': tab, 'camera_spp': nq * meta['cam_half_spp'], 'reference_spp': nh * meta['ref_half_spp'],
                                 'rel_l1': sum(float(np.abs(x - r).sum()) for x, r in zip(X, R)) / sr, 'bias_rel': (sx - sr) / sr})
    # C2 / C4 / C5: noise-corrected, independent table and camera halves
    hq, hh = Q // 2, H // 2
    def halves(comp):
        X1 = [mean([ro['TA'][c][q][comp] for q in range(hq)]) for c in range(nc_)]
        X2 = [mean([ro['TB'][c][q][comp] for q in range(hq, Q)]) for c in range(nc_)]
        R1 = [mean([refs[c][h][comp] for h in range(hh)]) for c in range(nc_)]
        R2 = [mean([refs[c][h][comp] for h in range(hh, H)]) for c in range(nc_)]
        return X1, X2, R1, R2
    for comp, key in (('HIGH', 'C2'), ('LOW', 'C4_LOW'), ('GI', 'C5_GI')):
        X1, X2, R1, R2 = halves(comp)
        out[key] = {f'block{k}': nc(X1, X2, R1, R2, k) for k in (1, 4, 16)}
        if comp == 'HIGH':
            out['per_camera'] = [{'camera': cams[c], **{f'block{k}': nc([X1[c]], [X2[c]], [R1[c]], [R2[c]], k) for k in (1, 16)}} for c in range(nc_)]
            for ci, (r0, r1, c0, c1), lab in CROPS:
                sl = lambda a: a[r0:r1, c0:c1]
                out['regions'][lab] = {'camera': ci, 'box': [r0, r1, c0, c1],
                                       **{f'block{k}': nc([sl(X1[ci])], [sl(X2[ci])], [sl(R1[ci])], [sl(R2[ci])], k) for k in (1, 4)}}
            maps = {}
            for c in range(nc_):
                xb, rb = (X1[c] + X2[c]) / 2, (R1[c] + R2[c]) / 2
                maps[f'absdiff_{c}'] = np.abs(xb - rb).astype(np.float32)
                maps[f'noise_sd_{c}'] = np.sqrt((X1[c] - X2[c]) ** 2 / 4 + (R1[c] - R2[c]) ** 2 / 4).astype(np.float32)
                maps[f'ref_high_{c}'] = rb.astype(np.float32); maps[f'oracle_high_{c}'] = xb.astype(np.float32)
            np.savez_compressed(maps_npz, **maps)
    # CG: group bias with 7 degrees of freedom
    for comp in ('HIGH', 'LOW', 'GI'):
        rall = [mean([refs[c][h][comp] for h in range(H)]) for c in range(nc_)]
        def gstat(cs):
            sr = sum(float(rall[c].sum()) for c in cs)
            d = np.array([sum(float((grp[c][g][comp] - refs[c][g][comp]).sum()) for c in cs) / sr for g in range(NG)])
            se = float(d.std(ddof=1) / np.sqrt(NG))
            return {'d_g': d.tolist(), 'bias': float(d.mean()), 'se': se, 't': float(d.mean() / max(se, 1e-300)), 'dof': NG - 1}
        out['CG_group_bias'][comp] = {'pooled': gstat(range(nc_)), 'per_camera': {cams[c]: gstat([c]) for c in range(nc_)}}
    # C3: table-noise share (same camera samples)
    for a, b, lab in (('O512', 'TAB', 'table_512spp_vs_full'), ('TA', 'TB', 'table_A_vs_table_B')):
        num = den = 0.0; ms = 0.0; r2 = 0.0
        for c in range(nc_):
            for q in range(Q):
                xa = ro[a][c][q]['HIGH'] if a != 'TAB' else (ro['TA'][c][q]['HIGH'] + ro['TB'][c][q]['HIGH']) / 2
                xb = ro[b][c][q]['HIGH'] if b != 'TAB' else (ro['TA'][c][q]['HIGH'] + ro['TB'][c][q]['HIGH']) / 2
                num += float(np.abs(xa - xb).sum()); den += float(xb.sum()); ms += float(((xa - xb) ** 2).sum()); r2 += float((xb ** 2).sum())
        out['C3'][lab] = {'rel_l1_same_camera_samples': num / den, 'rel_rmse_same_camera_samples': float(np.sqrt(ms / r2))}
    Path(out_json).write_text(json.dumps(out, indent=1))
    print('A2STAT_DONE', json.dumps({'C0_HIGH': out['C0_wl118c_condition']['HIGH'], 'C2_block1': out['C2']['block1'],
                                     'CG_HIGH': {k: out['CG_group_bias']['HIGH']['pooled'][k] for k in ('bias', 'se', 't')}}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
