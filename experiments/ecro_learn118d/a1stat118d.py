"""WL118D Stage A1 target-reliability statistics from independent replicas (CPU, process pool over lights; no model).

Input: rep118d reps output (per light L###: R replicas of 64 spp, f2 = single, fhF = global; whole = f2 + fhF).
Split: set A = even replicas, set B = odd replicas (independent). Budget s = 64 k: realization m of set A = mean of replicas
A[m k:(m + 1) k]; P = mean of set B (independent stand-in for the expectation, 32 x 64 spp = 2,048 spp for R = 64);
REF = mean of all R replicas (4,096 / 16,384 spp) for energy weights and positivity; SEL = mean of the second half of set A
(independent of Y_s^0 = first k of set A for k <= |A| / 2, and of P) selects the scored low-positive class (selection-bias free).

Per scene, component (whole / single / global) and budget s (pooled over lights by sums unless stated):
  conv_rel_l1            sum |Y_s^0 - Y_s^1| / sum P            (two independent s-estimates)
  rel_l1_vs_P            sum |Y_s^0 - P| / sum P
  var_ratio              sum_slots var_m(Y_s^m) / sum_slots (var64 / k)      (1 = finite-variance 1 / s scaling)
  energy_frac_rse_gt_1   share of REF energy in slots whose relative standard error at s, sqrt(var64 / k) / REF, exceeds 1 (0.3)
  zero_frac / false_zero_frac / false_zero_energy    slots with Y_s^0 = 0; among them REF > 0; their REF energy share
  lowpos_rel_l1          rel L1 of Y_s^0 vs P on low-positive cells (SEL > 0 and <= per-light 25th percentile of positive SEL)
  top1_precision / top1_energy_recall   top 1 % slots of Y_s^0 (whole-energy per (patch, bin), per light): share also in the
                         top 1 % of P; P-energy of the top 1 % of Y_s^0 over P-energy of the top 1 % of P
  top01_share            energy share of the top 0.1 % slots in Y_s^0 (and in P, REF)
  angular_cv             per (patch, channel) coefficient of variation over the 64 bins, REF-energy-weighted median
  loss scale statistics  for every realization m (<= 16): OWN (den from the target realization T, VDEN g = 0.5) and PRD (den
                         from P) loss-optimal common scale gamma* of P against T (three terms), separate single / global
                         scales, and the losses at scale 1 and at zero output; median / quartiles / mean / std over (light, m)
Budget-independent: max_share (share of a slot's replica sum carried by its largest replica; REF-energy-weighted quantiles),
histogram of log10(replica / slot mean) and the zero-replica share; REF self-check for lights with R >= 128 (two disjoint halves
of REF: rel L1).

    python a1stat118d.py <reps_dir> <out_json> [workers]
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

G = 0.5
COMPS = ('whole', 'single', 'global')
HB = np.linspace(-4, 3, 71)
MMAX = 16


def load(d, R):
    f2 = [np.load(d / f'f2_r{r:03d}.npy', mmap_mode='r') for r in range(R)]
    fh = [np.load(d / f'fhF_r{r:03d}.npy', mmap_mode='r') for r in range(R)]
    return f2, fh


def comps(x2, xh):
    return {'whole': x2 + xh, 'single': x2, 'global': xh}


def light_stats(args):
    d, R, chunk = args
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    d = Path(d)
    f2, fh = load(d, R)
    N = f2[0].shape[0]
    A, B = list(range(0, R, 2)), list(range(1, R, 2))
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128) if k <= len(A) // 2]
    # ---------- pass 1: full-size estimates, per-slot moments ----------
    full = {c: {'P': np.zeros((N, 64, 3)), 'REF': np.zeros((N, 64, 3)), 'SEL': np.zeros((N, 64, 3)), 's1': np.zeros((N, 64, 3)), 's2': np.zeros((N, 64, 3)),
                'mx': np.zeros((N, 64, 3)), 'Y': {k: [np.zeros((N, 64, 3)), np.zeros((N, 64, 3))] for k in ks}} for c in COMPS}
    hist = {c: np.zeros(len(HB) - 1) for c in COMPS}; zero_rep = {c: 0.0 for c in COMPS}; nz_rep = {c: 0.0 for c in COMPS}
    tot = np.zeros((R, 2))                                   # per replica table sums (single, global) for the per-light mean
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        X2 = np.stack([np.asarray(a[lo:hi], np.float64) for a in f2]); Xh = np.stack([np.asarray(a[lo:hi], np.float64) for a in fh])
        tot[:, 0] += X2.sum((1, 2, 3)); tot[:, 1] += Xh.sum((1, 2, 3))
        for c, X in comps(X2, Xh).items():
            F = full[c]
            F['P'][lo:hi] = X[B].mean(0); F['REF'][lo:hi] = X.mean(0); F['SEL'][lo:hi] = X[A[len(A) // 2:]].mean(0)
            F['s1'][lo:hi] = X.sum(0); F['s2'][lo:hi] = (X ** 2).sum(0); F['mx'][lo:hi] = X.max(0)
            for k in ks:
                for m in (0, 1):
                    F['Y'][k][m][lo:hi] = X[A[m * k:(m + 1) * k]].mean(0)
            mu = X.mean(0)
            pos = mu > 0
            r_ = X[:, pos] / mu[pos][None]
            zero_rep[c] += float((r_ == 0).sum()); nz = r_[r_ > 0]; nz_rep[c] += float(nz.size)
            hist[c] += np.histogram(np.log10(nz), HB)[0]
        del X2, Xh
    out = {'light': d.name, 'R': R, 'N': N, 'ks': ks, 'spp': [64 * k for k in ks], 'comp': {}}
    thr = {}
    for c in COMPS:
        F = full[c]; P, REF = F['P'], F['REF']
        var64 = np.maximum(F['s2'] / R - (F['s1'] / R) ** 2, 0) * R / max(R - 1, 1)
        e = REF.sum(-1)                                        # per (patch, bin) energy for ranking
        e_flat = e.reshape(-1); n_slot = e_flat.size
        top1 = max(1, int(0.01 * n_slot)); top01 = max(1, int(0.001 * n_slot))
        pos = REF > 0
        SEL = F['SEL']; spos = SEL > 0
        q25 = np.quantile(SEL[spos], 0.25) if spos.any() else 0.0
        low = spos & (SEL <= q25)
        Pe = P.sum(-1).reshape(-1)
        topP = np.argpartition(-Pe, top1)[:top1]; setP = np.zeros(n_slot, bool); setP[topP] = True
        thr[c] = {'top1_mask_ref': None}
        o = {'sum_P': float(P.sum()), 'sum_REF': float(REF.sum()),
             'ref_top01_share': float(np.sort(e_flat)[-top01:].sum() / max(e_flat.sum(), 1e-300)),
             'P_top01_share': float(np.sort(Pe)[-top01:].sum() / max(Pe.sum(), 1e-300))}
        # angular CV per (patch, channel) over bins, REF-energy weighted median
        def cv(X):
            m_ = X.mean(1); s_ = X.std(1)
            ok = m_ > 0
            w = m_[ok]; v = s_[ok] / m_[ok]
            o_ = np.argsort(v); cw = np.cumsum(w[o_]) / w.sum()
            return float(v[o_][np.searchsorted(cw, 0.5)])
        o['angular_cv_REF'] = cv(REF); o['angular_cv_P'] = cv(P)
        ms = F['mx'] / np.maximum(F['s1'], 1e-300)
        okm = F['s1'] > 0
        w = REF[okm]; v = ms[okm]; o_ = np.argsort(v); cw = np.cumsum(w[o_]) / max(w.sum(), 1e-300)
        o['max_share_energy_weighted_quantiles'] = {q: float(v[o_][min(len(v) - 1, np.searchsorted(cw, q))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
        o['replica_log10_ratio_hist'] = hist[c].tolist(); o['zero_replica_share_of_positive_mean_slots'] = zero_rep[c] / max(zero_rep[c] + nz_rep[c], 1)
        o['budgets'] = {}
        for k in ks:
            Y0, Y1 = F['Y'][k]
            sP = max(float(P.sum()), 1e-300)
            rse = np.sqrt(var64 / k) / np.maximum(REF, 1e-300)
            z = Y0 == 0
            Ye = Y0.sum(-1).reshape(-1)
            topY = np.argpartition(-Ye, top1)[:top1]
            topY01 = np.sort(Ye)[-top01:].sum() / max(Ye.sum(), 1e-300)
            b = {'conv_rel_l1': float(np.abs(Y0 - Y1).sum() / sP), 'rel_l1_vs_P': float(np.abs(Y0 - P).sum() / sP),
                 'energy_frac_rse_gt_1': float(REF[rse > 1].sum() / max(REF.sum(), 1e-300)),
                 'energy_frac_rse_gt_0.3': float(REF[rse > 0.3].sum() / max(REF.sum(), 1e-300)),
                 'zero_frac': float(z.mean()), 'false_zero_frac': float((z & pos).sum() / max(z.sum(), 1)),
                 'false_zero_energy': float(REF[z & pos].sum() / max(REF.sum(), 1e-300)),
                 'lowpos_rel_l1': float(np.abs(Y0 - P)[low].sum() / max(P[low].sum(), 1e-300)),
                 'top1_precision': float(setP[topY].mean()), 'top1_energy_recall': float(Pe[topY].sum() / max(Pe[topP].sum(), 1e-300)),
                 'top01_share': float(topY01), 'angular_cv': cv(Y0), 'sum_Y_over_P': float(Y0.sum() / sP)}
            o['budgets'][64 * k] = b
        o['var64_mean'] = float(var64.mean())
        out['comp'][c] = o
    # ---------- pass 2: loss-scale statistics and variance scaling over realizations ----------
    lm = {k: [] for k in ks}
    for k in ks:
        M = min(MMAX, len(A) // k)
        acc = {m: {'own': np.zeros(8), 'prd': np.zeros(8)} for m in range(M)}
        vsum = {c: [0.0, 0.0] for c in COMPS}
        for lo in range(0, N, chunk):
            hi = min(N, lo + chunk)
            X2 = np.stack([np.asarray(f2[r][lo:hi], np.float64) for r in A[:M * k]]).reshape(M, k, hi - lo, 64, 3).mean(1)
            Xh = np.stack([np.asarray(fh[r][lo:hi], np.float64) for r in A[:M * k]]).reshape(M, k, hi - lo, 64, 3).mean(1)
            Ps, Ph = full['single']['P'][lo:hi], full['global']['P'][lo:hi]; Pw = Ps + Ph
            # light-wide means of each realization and of P for the denominators
            for m in range(M):
                Ts, Th = X2[m], Xh[m]; Tw = Ts + Th
                Tmean = (tot[A[m * k:(m + 1) * k]].sum(1)).mean() / (N * 64 * 3)
                Pmean = (full['whole']['P'].sum()) / (N * 64 * 3)
                for nm, den in (('own', Tw.mean(1, keepdims=True) + G * Tmean), ('prd', Pw.mean(1, keepdims=True) + G * Pmean)):
                    d2 = 1.0 / np.maximum(den, 1e-300) ** 2
                    # [num_w, den_w, num_s, den_s, num_g, den_g, L1, L0]  (sums over cells; mean = / n_cells)
                    a = acc[m][nm]
                    a[0] += (Pw * Tw * d2).sum(); a[1] += (Pw * Pw * d2).sum()
                    a[2] += (Ps * Ts * d2).sum(); a[3] += (Ps * Ps * d2).sum()
                    a[4] += (Ph * Th * d2).sum(); a[5] += (Ph * Ph * d2).sum()
                    a[6] += (((Pw - Tw) ** 2 + (Ps - Ts) ** 2 + (Ph - Th) ** 2) * d2).sum()
                    a[7] += ((Tw ** 2 + Ts ** 2 + Th ** 2) * d2).sum()
            if M > 1:
                for c, X in comps(X2, Xh).items():
                    vsum[c][0] += float(X.var(0, ddof=1).sum())
            del X2, Xh
        for c in COMPS:
            if M > 1:
                F = full[c]
                var64 = np.maximum(F['s2'] / R - (F['s1'] / R) ** 2, 0) * R / max(R - 1, 1)
                out['comp'][c]['budgets'][64 * k]['var_ratio'] = vsum[c][0] / max(float(var64.sum()) / k, 1e-300)
        for m in range(M):
            for nm in ('own', 'prd'):
                a = acc[m][nm]
                lm[k].append({'loss': nm, 'm': m, 'gamma_common': (a[0] + a[2] + a[4]) / max(a[1] + a[3] + a[5], 1e-300),
                              'scale_single': a[2] / max(a[3], 1e-300), 'scale_global': a[4] / max(a[5], 1e-300),
                              'loss_at_1_over_loss_at_0': a[6] / max(a[7], 1e-300)})
    out['loss_scale'] = {64 * k: v for k, v in lm.items()}
    if R >= 128:                                               # REF self-check: two disjoint halves
        h1 = {c: np.zeros((N, 64, 3)) for c in COMPS}; h2 = {c: np.zeros((N, 64, 3)) for c in COMPS}
        for lo in range(0, N, chunk):
            hi = min(N, lo + chunk)
            X2 = np.stack([np.asarray(a[lo:hi], np.float64) for a in f2]); Xh = np.stack([np.asarray(a[lo:hi], np.float64) for a in fh])
            for c, X in comps(X2, Xh).items():
                h1[c][lo:hi] = X[:R // 2].mean(0); h2[c][lo:hi] = X[R // 2:].mean(0)
        out['ref_halves_rel_l1'] = {c: float(np.abs(h1[c] - h2[c]).sum() / max(float((h1[c] + h2[c]).sum() / 2), 1e-300)) for c in COMPS}
        out['ref_halves_spp'] = 64 * (R // 2)
    return out


def main(reps_dir, out_json, workers=6):
    reps_dir = Path(reps_dir)
    meta = json.loads((reps_dir / 'reps_meta.json').read_text())
    jobs = []
    for li, m in sorted(meta['lights'].items(), key=lambda x: -x[1]['replicas']):
        jobs.append((str(reps_dir / f'L{int(li):03d}'), m['replicas'], 512 if m['replicas'] > 64 else 2048))
    with ProcessPoolExecutor(int(workers)) as ex:
        res = list(ex.map(light_stats, jobs))
    # pool over lights (sums for ratios of sums; medians over (light, m) for the loss scales)
    pooled = {}
    for c in COMPS:
        pooled[c] = {}
        spps = sorted({s for r in res for s in r['comp'][c]['budgets']}, key=int)
        for s in spps:
            rs = [r for r in res if s in r['comp'][c]['budgets']]
            w = np.array([r['comp'][c]['sum_P'] for r in rs]); w = w / w.sum()
            keys = rs[0]['comp'][c]['budgets'][s].keys()
            pooled[c][s] = {k_: float(sum(wi * r['comp'][c]['budgets'][s].get(k_, np.nan) for wi, r in zip(w, rs))) for k_ in keys}
            pooled[c][s]['n_lights'] = len(rs)
    ls = {}
    for s in sorted({s for r in res for s in r['loss_scale']}, key=int):
        rows = [x for r in res if s in r['loss_scale'] for x in r['loss_scale'][s]]
        ls[s] = {}
        for nm in ('own', 'prd'):
            v = {q: np.array([x[q] for x in rows if x['loss'] == nm]) for q in ('gamma_common', 'scale_single', 'scale_global', 'loss_at_1_over_loss_at_0')}
            ls[s][nm] = {q: {'median': float(np.median(a)), 'q25': float(np.quantile(a, .25)), 'q75': float(np.quantile(a, .75)),
                             'mean': float(a.mean()), 'std': float(a.std()), 'n': int(a.size)} for q, a in v.items()}
    Path(out_json).write_text(json.dumps({'pooled_weighted_by_light_sum_P': pooled, 'loss_scale': ls, 'per_light': res,
                                          'hist_edges_log10': HB.tolist()}, indent=1))
    print('A1STAT_DONE', len(res), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
