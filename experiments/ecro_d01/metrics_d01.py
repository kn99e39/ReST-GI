"""WL119A (D01) metric helpers (numpy only). Images are [H, W, 3] radiance; scalars use the RGB sum per pixel (XDT convention)."""
import math
import numpy as np

BLOCK = 8
MIN_BLOCK_PIX = 16


def lum(x):
    return np.asarray(x, np.float64).sum(-1)


def roi_mean(x, m):
    x = lum(x)
    return float(x[m].mean()) if m.any() else float('nan')


def blocks(x, m, b=BLOCK):
    """Block means of the masked pixels of a scalar image x [H, W] (or [H, W, 3] summed) -> (means, weights) for blocks with at
    least MIN_BLOCK_PIX masked pixels."""
    x = lum(x) if x.ndim == 3 else np.asarray(x, np.float64)
    H, W = x.shape
    xs = (x * m).reshape(H // b, b, W // b, b).sum((1, 3)); cs = m.reshape(H // b, b, W // b, b).sum((1, 3)).astype(np.float64)
    ok = cs >= MIN_BLOCK_PIX
    return xs[ok] / cs[ok], cs[ok]


def debiased_rel_rms(x1, h1, x2, h2, m, boot=200, seed=0):
    """Representation error of an estimate x against a target h with the noise removed in expectation: (x1, h1) and (x2, h2) come
    from independent replicas (table replica, camera seed). Block level. Returns (value, bootstrap SE, number of blocks)."""
    a, w = blocks(x1, m); b_, _ = blocks(h1, m); c, _ = blocks(x2, m); d, _ = blocks(h2, m)
    if len(w) == 0:
        return float('nan'), float('nan'), 0
    num = w * (a - b_) * (c - d); den = w * b_ * d

    def val(idx):
        dd = den[idx].sum()
        return math.sqrt(max(num[idx].sum(), 0.0) / dd) if dd > 0 else float('nan')
    v = val(np.arange(len(w)))
    rng = np.random.default_rng(seed)
    bs = [val(rng.integers(0, len(w), len(w))) for _ in range(boot)]
    return v, float(np.nanstd(bs)), int(len(w))


def rel_rms_noisy(x, h, m):
    """Plain block relative RMS (noise included)."""
    a, w = blocks(x, m); b_, _ = blocks(h, m)
    return float(math.sqrt((w * (a - b_) ** 2).sum() / (w * b_ ** 2).sum())) if len(w) else float('nan')


def noise_floor(x1, x2, m):
    """Relative RMS noise of ONE replica from two independent replicas: rms(x1 - x2) / sqrt(2) / rms(mean)."""
    a, w = blocks(x1, m); b_, _ = blocks(x2, m)
    if not len(w):
        return float('nan')
    t = 0.5 * (a + b_)
    return float(math.sqrt((w * (a - b_) ** 2).sum() / 2 / (w * t ** 2).sum()))


def signed_bias(x, h, m):
    return float(lum(x)[m].sum() / lum(h)[m].sum() - 1) if m.any() else float('nan')


def dilate(m, k):
    for _ in range(k):
        e = m.copy(); e[1:] |= m[:-1]; e[:-1] |= m[1:]; e[:, 1:] |= m[:, :-1]; e[:, :-1] |= m[:, 1:]; m = e
    return m


def slope_corr(dx, dh, w):
    """Weighted least-squares slope of dx on dh (through the origin) and the weighted correlation."""
    if len(w) < 3:
        return float('nan'), float('nan')
    s = float((w * dx * dh).sum() / max((w * dh * dh).sum(), 1e-300))
    mx = (w * dx).sum() / w.sum(); mh = (w * dh).sum() / w.sum()
    cov = (w * (dx - mx) * (dh - mh)).sum(); vx = (w * (dx - mx) ** 2).sum(); vh = (w * (dh - mh) ** 2).sum()
    return s, float(cov / math.sqrt(max(vx * vh, 1e-300)))
