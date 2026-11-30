"""WL116A Stage A1 - bias-variance attribution on the EXISTING WL116 Stage A evidence (SELECTION capture views: pooled J16_8 n = 64 per
slot and its two independent parity half tables n = 32; WL114 full-depth references). No new rendering.

For each capture view and each gate class that depends on the HIGH table:
  * window error e_w (R1L, 5 x 5): pooled e_p and halves e_0, e_1. The readout is linear in the table, so the table-noise part of the
    pooled window error has variance v_w = ((e_0 - e_1) / 2)^2 (unbiased per window), and the systematic window energy is
    s_w^2 = e_p^2 - v_w (expected-field accuracy, per window; can be negative for single windows: an estimate, not a value).
  * silhouette relative RMSE (R5a): table-noise energy N = mean_sil ((Y_0 - Y_1) / 2)^2 / ref^2 (pooled-table noise), systematic energy
    RMSE_p^2 - N; predicted RMSE at n per slot: sqrt(sys^2 + N * 64 / n).
  * regional biases (R1, rings): pooled and half values (noise ~ |b_0 - b_1| / 2).
Camera-path sampling noise is NOT part of these differences (the two tables are read with the SAME camera streams), and the reference noise
is the same for all tables; both are handled inside the approved gate statistics (kappa, two paired streams).

Prediction for the precision plan: at n per slot the table-noise variance scales 64 / n; per window the predicted noise SD is
sqrt(v_w * 64 / n); a window is predicted to fail if |e_sys| - z_B * se_cam > tau with the noise added, evaluated by Monte Carlo over
Gaussian table noise (descriptive planning tool only; the decision uses the actual gate metrics of actual tables).
  python a1_116a.py WL116_ROOT OUT_JSON
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import stageA116 as SA  # noqa: E402
from scipy import stats  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view as swv  # noqa: E402

TAU = 0.03
NS = (64, 128, 256, 512, 1024, 2048)


def load(root, tag):
    ex = []
    for j in range(2):
        with np.load(root / 'stageA' / 'streams' / f'stream_{tag}_{j}.npz') as z:
            ex.append({k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')})
    return ex


def window_stats(Ms, Rs, centres, kappa, size=5):
    """per-window (e, se) of the approved R1L test (metrics113.windows statements, returned per window)."""
    h = size // 2
    yM = [MX.lum(m) for m in Ms]; yR = [MX.lum(r) for r in Rs]
    d0, d1 = yM[0] - yR[0], yM[1] - yR[1]
    pad = lambda a: np.pad(a, h, mode='edge')
    md = swv(pad(0.5 * (d0 + d1)), (size, size)).mean((-1, -2))
    mr = swv(pad(0.5 * (yR[0] + yR[1])), (size, size)).mean((-1, -2))
    vd = swv(pad(d0 - d1), (size, size)).var((-1, -2), ddof=1)
    e = md / np.maximum(mr, 1e-9); se = np.sqrt(kappa * vd / (4 * size * size)) / np.maximum(mr, 1e-9)
    ys, xs = np.nonzero(centres)
    return e[ys, xs], se[ys, xs], len(ys)


def view(root, tag, v):
    st, gb = AB.load_refs(root, tag, dict(v, cls='HELD_SEEN'))
    ex = load(root, tag)
    out, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, ['PC4', 'J16_4', 'J16_8', 'J16_8h0', 'J16_8h1', 'CARA8'], ex)
    cen = g3['win_floor'] | g3['win_sphere_low'] | g3['silhouette']
    W = {a: window_stats(Mc[a], Rf, cen, kap) for a in ('J16_8', 'J16_8h0', 'J16_8h1', 'J16_4', 'PC4')}
    ep, se, nw = W['J16_8']; e0, _, _ = W['J16_8h0']; e1, _, _ = W['J16_8h1']
    z = float(stats.norm.ppf(1 - 0.05 / (2 * nw)))
    v_raw = ((e0 - e1) / 2) ** 2                              # pooled-table noise variance per window (unbiased, 1 dof)
    # local average of the 1-dof estimates over neighbouring window centres (15 x 15 px) -> stable per-window noise variance
    from scipy.ndimage import uniform_filter
    ys, xs = np.nonzero(cen)
    img_v = np.zeros(cen.shape); img_n = np.zeros(cen.shape)
    img_v[ys, xs] = v_raw; img_n[ys, xs] = 1.0
    v_w = (uniform_filter(img_v, 15) / np.maximum(uniform_filter(img_n, 15), 1e-12))[ys, xs]
    sys2 = ep ** 2 - v_w
    # predicted failing windows vs per-slot n (Gaussian table-noise Monte Carlo around the systematic estimate)
    rng = np.random.default_rng(1162001)
    esys = np.sign(ep) * np.sqrt(np.maximum(sys2, 0))
    pred = {}
    for n in NS:
        sd = np.sqrt(v_w * 64 / n)
        f = [int(((np.abs(esys + sd * rng.standard_normal(nw)) - z * se) > TAU).sum()) for _ in range(20)]
        pred[n] = {'median': float(np.median(f)), 'p90': float(np.percentile(f, 90))}
    # silhouette RMSE decomposition (same streams; ref = mean of the reference halves)
    sil = g3['silhouette']
    ref = 0.5 * (Rf[0] + Rf[1])
    refm = float(np.mean(ref[sil] ** 2)) ** 0.5 if sil.any() else float('nan')
    rm = lambda a: MX.rel_rmse(Mc[a], Rf, sil)
    Ntab = float(np.mean(((0.5 * (Mc['J16_8h0'][0] + Mc['J16_8h0'][1]) - 0.5 * (Mc['J16_8h1'][0] + Mc['J16_8h1'][1])) / 2)[sil] ** 2)) / refm ** 2 if sil.any() else float('nan')
    r_p = rm('J16_8'); r_pc4 = rm('PC4'); sys_sil = max(r_p ** 2 - Ntab, 0.0)
    sil_pred = {n: math.sqrt(sys_sil + Ntab * 64 / n) for n in NS}
    near = {a: MX.rel_bias(Mc[a], Rf, g3['near'], kap)['b'] for a in ('J16_8', 'J16_8h0', 'J16_8h1')} if g3['near'].any() else {}
    rings = {a: [MX.rel_bias(Mc[a], Rf, m, kap)['b'] for m in g3['rings']] for a in ('J16_8', 'J16_8h0', 'J16_8h1')}
    return {'windows': nw, 'z_bonferroni': z, 'kappa': kap,
            'R1L_failing': {a: int(((np.abs(W[a][0]) - z * W[a][1]) > TAU).sum()) for a in W},
            'window_noise_sd_pooled_median': float(np.median(np.sqrt(v_w))), 'window_noise_sd_pooled_p99': float(np.percentile(np.sqrt(v_w), 99)),
            'window_camera_se_median': float(np.median(se)),
            'window_sys_rms': float(math.sqrt(max(float(np.mean(sys2)), 0))), 'window_noise_rms': float(math.sqrt(float(np.mean(v_w)))),
            'windows_failing_sys_only_estimate': int(((np.abs(esys) - z * se) > TAU).sum()),
            'predicted_R1L_failing_vs_n': pred,
            'sil_rmse': {'J16_8': r_p, 'PC4': r_pc4, 'limit_1.10xPC4': 1.10 * r_pc4, 'table_noise_part_at_n64': math.sqrt(Ntab) if Ntab == Ntab else None,
                         'systematic_part': math.sqrt(sys_sil), 'predicted_vs_n': sil_pred},
            'near_bias': near, 'ring_bias': rings}


def main(root, out):
    root = Path(root)
    V = SA.views(); res = {}
    for tag in C.CAPTURE_VIEWS:
        key, dg, g, l, cam, seeds = V[tag]
        res[tag] = view(root, tag, {'g': g, 'l': l, 'key': key})
        r = res[tag]
        print(tag, 'R1L', r['R1L_failing'], 'sys-only', r['windows_failing_sys_only_estimate'], 'pred', {n: r['predicted_R1L_failing_vs_n'][n]['median'] for n in NS},
              'sil', {k: (round(100 * v, 3) if isinstance(v, float) else v) for k, v in r['sil_rmse'].items() if k != 'predicted_vs_n'},
              {n: round(100 * x, 3) for n, x in r['sil_rmse']['predicted_vs_n'].items()}, flush=True)
    C.jd(res, Path(out))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
