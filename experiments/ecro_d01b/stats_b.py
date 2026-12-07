"""WL119B (D01B) statistics (numpy only), shared by the analyses (frozen with protocol/d01b.json).

Conventions (protocol 'statistics'):
  * scalar per pixel = RGB sum (WL119A / XDT convention);
  * ROI means and ratios carry a launch-level jackknife SE: every camera job stores per-launch ROI sums (each 32-spp launch has its
    own random stream), the delete-one-launch jackknife gives the SE of any smooth function of the ROI means;
  * the debiased block metric eps = sqrt(max(sum_b w (x1 - h1)(x2 - h2), 0) / sum_b w h1 h2) of WL119A (two independent replicas),
    with a launch-jackknife SE when per-launch block sums exist (else the WL119A block bootstrap, reported as such);
  * n_eff = (sum w h1 h2)^2 / sum (w h1 h2)^2 per ROI; n_eff < 20 -> NOT EVALUABLE when the SE is the block bootstrap (its validity
    rests on block independence); a launch-jackknife SE (>= 2 launches per seed, >= 20 full blocks) does not depend on n_eff, which
    is then reported descriptively (support_gate; pre-freeze decision D1);
  * three-state verdict: ADEQUATE iff value <= tol and SE <= tol / 3; INADEQUATE iff value - 2 SE > tol; else PRECISION_LIMITED;
    a missing value, or an n_eff below N_EFF_MIN passed through support_gate, -> NOT_EVALUABLE.
"""
import math
import numpy as np

BLOCK = 8
MIN_BLOCK_PIX = 16
N_EFF_MIN = 20
MIN_FULL_BLOCKS = 20        # a launch-jackknife block SE needs >= 20 blocks entirely inside the ROI (else the block bootstrap is primary)


def lum(x):
    return np.asarray(x, np.float64).sum(-1)


def jackknife(stat, samples):
    """Delete-one jackknife SE of stat(list_of_samples) over a list of per-launch (or per-pass) items. Returns (value, se)."""
    n = len(samples)
    v = stat(samples)
    if n < 2:
        return v, float('nan')
    loo = np.array([stat(samples[:i] + samples[i + 1:]) for i in range(n)], np.float64)
    ok = np.isfinite(loo)
    if ok.sum() < 2:
        return v, float('nan')
    m = loo[ok].mean()
    return v, float(math.sqrt((ok.sum() - 1) / ok.sum() * ((loo[ok] - m) ** 2).sum()))


def launch_roi_means(launch_roi, launch_spp, npix):
    """Per-launch ROI sums [L, R, K, 3] (raw contributions) -> list over launches of per-ROI per-bucket mean radiance (RGB summed)
    [R, K] for that launch (sum / (spp_launch * npix))."""
    x = lum(launch_roi)                                    # [L, R, K]
    return [x[i] / (launch_spp[i] * npix[:, None]) for i in range(x.shape[0])]


def pooled_launch_stat(launch_items, launch_spp, f):
    """Statistic f(mean over launches weighted by spp) with a delete-one-launch jackknife SE. launch_items: list of arrays (per launch
    means); weights = launch spp."""
    w = np.asarray(launch_spp, np.float64)

    def stat(idx):
        ww = w[idx]
        m = sum(launch_items[i] * w[i] for i in idx) / ww.sum()
        return f(m)
    idx = list(range(len(launch_items)))
    v = stat(idx)
    if len(idx) < 2:
        return v, float('nan')
    loo = np.array([stat(idx[:i] + idx[i + 1:]) for i in range(len(idx))], np.float64)
    m = np.nanmean(loo)
    return v, float(math.sqrt((len(idx) - 1) / len(idx) * np.nansum((loo - m) ** 2)))


def blocks(x, m, b=BLOCK):
    """Block means of the masked pixels of x [H, W] (or [H, W, 3] summed) -> (means, weights, ok mask) for blocks with >= MIN_BLOCK_PIX."""
    x = lum(x) if np.ndim(x) == 3 else np.asarray(x, np.float64)
    H, W = x.shape
    xs = (x * m).reshape(H // b, b, W // b, b).sum((1, 3)); cs = m.reshape(H // b, b, W // b, b).sum((1, 3)).astype(np.float64)
    ok = cs >= MIN_BLOCK_PIX
    return xs[ok] / cs[ok], cs[ok], ok


def debiased(x1, h1, x2, h2, m, boot=200, seed=0):
    """WL119A debiased block metric with the block bootstrap SE (used where no per-launch blocks exist). Returns dict."""
    a, w, _ = blocks(x1, m); b_, _, _ = blocks(h1, m); c, _, _ = blocks(x2, m); d, _, _ = blocks(h2, m)
    if len(w) == 0:
        return {'eps': float('nan'), 'se': float('nan'), 'blocks': 0, 'n_eff': 0.0}
    num = w * (a - b_) * (c - d); den = w * b_ * d

    def val(idx):
        dd = den[idx].sum()
        return math.sqrt(max(num[idx].sum(), 0.0) / dd) if dd > 0 else float('nan')
    v = val(np.arange(len(w)))
    rng = np.random.default_rng(seed)
    bs = [val(rng.integers(0, len(w), len(w))) for _ in range(boot)]
    n_eff = float(den.sum() ** 2 / max((den ** 2).sum(), 1e-300))
    return {'eps': v, 'se': float(np.nanstd(bs)), 'se_kind': 'block_bootstrap', 'blocks': int(len(w)), 'n_eff': n_eff,
            'signed_sq': float(num.sum() / max(den.sum(), 1e-300))}


def debiased_launch(X1, H1, X2, H2, ok, wts):
    """Debiased block metric from per-launch block sums: X1, H1 [L1, nb] (estimate / target, replica 1 launches), X2, H2 [L2, nb]
    (replica 2); ok [nb] blocks used, wts [nb] block pixel counts. Block means = launch sum / (n_launch). SE: jackknife over the launches
    of both replicas (delete-one). Returns dict."""
    X1, H1, X2, H2 = [np.asarray(a, np.float64)[:, ok] for a in (X1, H1, X2, H2)]
    w = np.asarray(wts, np.float64)[ok]

    def val(i1, i2):
        a = X1[i1].mean(0); b_ = H1[i1].mean(0); c = X2[i2].mean(0); d = H2[i2].mean(0)
        den = (w * b_ * d).sum()
        return math.sqrt(max((w * (a - b_) * (c - d)).sum(), 0.0) / den) if den > 0 else float('nan')
    L1, L2 = X1.shape[0], X2.shape[0]
    a1, a2 = list(range(L1)), list(range(L2))
    v = val(a1, a2)
    loo = [val(a1[:i] + a1[i + 1:], a2) for i in range(L1)] + [val(a1, a2[:i] + a2[i + 1:]) for i in range(L2)]
    loo = np.array(loo, np.float64)
    # two-sample jackknife: variance contributions of each replica's launches
    l1, l2 = loo[:L1], loo[L1:]
    var = (L1 - 1) / L1 * np.nansum((l1 - np.nanmean(l1)) ** 2) + (L2 - 1) / L2 * np.nansum((l2 - np.nanmean(l2)) ** 2)
    b_ = H1.mean(0); d = H2.mean(0); den = w * b_ * d
    n_eff = float(den.sum() ** 2 / max((den ** 2).sum(), 1e-300))
    a = X1.mean(0); c = X2.mean(0)
    return {'eps': v, 'se': float(math.sqrt(var)), 'se_kind': 'launch_jackknife', 'blocks': int(ok.sum()), 'n_eff': n_eff,
            'signed_sq': float((w * (a - b_) * (c - d)).sum() / max(den.sum(), 1e-300)),
            'energy_ratio': float((w * (a + c)).sum() / max((w * (b_ + d)).sum(), 1e-300))}


def block_ok(m, b=BLOCK):
    H, W = m.shape
    cs = m.reshape(H // b, b, W // b, b).sum((1, 3)).astype(np.float64).ravel()
    return cs >= MIN_BLOCK_PIX, cs


def support_gate(n_eff, se_kind, blocks=None, n_launch=None):
    """The n_eff to pass to three_state (pre-freeze decision D1: the n_eff >= N_EFF_MIN support gate applies to block-bootstrap SEs only).
    Returns n_eff when the SE is the masked-pixel block bootstrap or of unknown kind (the bootstrap's validity rests on block
    independence, so a concentrated ROI with n_eff < N_EFF_MIN is NOT_EVALUABLE), and None for a launch-jackknife SE (se_kind starting
    with 'launch_jackknife': the launches, not the blocks, are the independent units, so with >= 2 launches per seed on >= MIN_FULL_BLOCKS
    full blocks the SE does not depend on n_eff, which is then reported descriptively). blocks / n_launch (optional; the row's full-block
    count and launches per seed): when given, a launch-jackknife row with fewer than MIN_FULL_BLOCKS blocks or fewer than 2 launches on a
    seed is gated like the bootstrap."""
    jk = str(se_kind or '').startswith('launch_jackknife')
    if jk and blocks is not None and np.isfinite(blocks) and blocks < MIN_FULL_BLOCKS:
        jk = False
    if jk and n_launch is not None and int(np.min(np.atleast_1d(n_launch))) < 2:
        jk = False
    return None if jk else n_eff


def three_state(value, se, tol, n_eff=None, se_max=None):
    """ADEQUATE / INADEQUATE / PRECISION_LIMITED / NOT_EVALUABLE (protocol statistics). se_max: the precision condition of ADEQUATE
    (default tol / 3; Stage D uses WL119A's 0.015). n_eff: the support gate (n_eff < N_EFF_MIN -> NOT_EVALUABLE); pass
    support_gate(n_eff, se_kind) so that a launch-jackknife SE is not gated (None disables the gate)."""
    if value is None or not np.isfinite(value):
        return 'NOT_EVALUABLE'
    if n_eff is not None and n_eff < N_EFF_MIN:
        return 'NOT_EVALUABLE'
    if value <= tol and np.isfinite(se) and se <= (tol / 3 if se_max is None else se_max):
        return 'ADEQUATE'
    if np.isfinite(se) and value - 2 * se > tol:
        return 'INADEQUATE'
    return 'PRECISION_LIMITED'


def boot_lights(num, den, n=400, seed=0):
    """Pooled sqrt(sum num / sum den) over lights with a bootstrap-over-lights 95 % CI and SE."""
    num = np.asarray(num, np.float64); den = np.asarray(den, np.float64)
    v = math.sqrt(max(num.sum(), 0) / max(den.sum(), 1e-300))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        j = rng.integers(0, len(num), len(num))
        bs.append(math.sqrt(max(num[j].sum(), 0) / max(den[j].sum(), 1e-300)))
    return {'value': v, 'ci95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], 'se': float(np.std(bs))}


def paired_diff_lights(numA, denA, numB, denB, n=400, seed=0):
    """Paired held-out difference Delta = e(A) - e(B) of pooled debiased errors over the same lights, bootstrap-over-lights CI."""
    numA, denA, numB, denB = [np.asarray(x, np.float64) for x in (numA, denA, numB, denB)]
    f = lambda j: math.sqrt(max(numA[j].sum(), 0) / max(denA[j].sum(), 1e-300)) - math.sqrt(max(numB[j].sum(), 0) / max(denB[j].sum(), 1e-300))
    idx = np.arange(len(numA))
    v = f(idx)
    rng = np.random.default_rng(seed)
    bs = [f(rng.integers(0, len(idx), len(idx))) for _ in range(n)]
    return {'delta': v, 'ci95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], 'se': float(np.std(bs))}
