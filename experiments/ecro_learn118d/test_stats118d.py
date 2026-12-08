"""WL118D synthetic tests of the Stage A statistical contract (CPU, no renderer).

T1  a2stat118d.nc: with X and R of equal expectation and independent heavy-tailed noise, nc_sys_rel_rmse ~ 0 although the raw
    error is large; with a known relative systematic error e, nc_sys_rel_rmse ~ e (noise-corrected numerator and denominator).
T2  CG group bias: the 3-SE test with 8 independent groups (7 dof) has a small false-positive rate under zero bias, unlike the
    one-pair split-half SE (Cauchy-like ratio, ~20 %).
T3  eval118d-style nc_rel_rmse of the expectation predictor against a noisy two-half target is ~ 0, while its rel L1 stays large
    (rel L1 against a noisy target is dominated by target noise; half-vs-half rel L1 is a noise level, not an error floor).

    python test_stats118d.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2stat118d as A2  # noqa: E402


def heavy(rng, mu, n_samples):
    """mean of n_samples draws of a nonnegative heavy-tailed unbiased estimator of mu (Pareto-like, alpha 1.6)."""
    a = 1.6
    x = rng.pareto(a, size=(n_samples,) + mu.shape) + 1.0          # mean a / (a - 1)
    return mu * (x * (a - 1) / a).mean(0)


def t1(rng):
    mu = rng.uniform(0.1, 1.0, (48, 64, 1)) ** 3
    res = {}
    for e in (0.0, 0.2):
        xs = [heavy(rng, mu * (1 + e), 64) for _ in range(2)]; rs = [heavy(rng, mu, 64) for _ in range(2)]
        r = A2.nc([xs[0]], [xs[1]], [rs[0]], [rs[1]], 1)
        res[e] = r
        print(f'T1 e={e}: raw_rel_rmse {r["raw_rel_rmse"]:.3f} nc_sys_rel_rmse {r["nc_sys_rel_rmse"]:.3f}')
    assert res[0.0]['nc_sys_rel_rmse'] < 0.1 and res[0.0]['raw_rel_rmse'] > 0.1, res[0.0]
    assert abs(res[0.2]['nc_sys_rel_rmse'] - 0.2) < 0.08, res[0.2]


def t2(rng, trials=2000):
    mu = rng.uniform(0.1, 1.0, (16, 16, 1))
    fp_g = fp_h = 0
    for _ in range(trials):
        d = np.array([(heavy(rng, mu, 16) - heavy(rng, mu, 16)).sum() / mu.sum() for _ in range(8)])
        se = d.std(ddof=1) / np.sqrt(8)
        fp_g += abs(d.mean()) > 3 * se
        h1 = (heavy(rng, mu, 16) - heavy(rng, mu, 16)).sum(); h2 = (heavy(rng, mu, 16) - heavy(rng, mu, 16)).sum()
        fp_h += abs((h1 + h2) / 2) > 3 * abs(h1 - h2) / 2
    print(f'T2 false-positive rate at 3 SE: group (7 dof) {fp_g / trials:.3f}, one-pair split-half {fp_h / trials:.3f}')
    assert fp_g / trials < 0.05 and fp_h / trials > 0.1


def t3(rng):
    mu = rng.uniform(0.0, 1.0, (4096,)) ** 4
    h0, h1 = heavy(rng, mu, 2), heavy(rng, mu, 2)
    t = (h0 + h1) / 2; p = mu
    v4, v5, v6 = ((p - t) ** 2).sum(), ((h0 - h1) ** 2).sum() / 4, (t ** 2).sum()
    nc = np.sqrt(max(v4 - v5, 0) / (v6 - v5)); rl1 = np.abs(p - t).sum() / t.sum(); fl = np.abs(h0 - h1).sum() / 2 / t.sum()
    print(f'T3 expectation predictor: nc_rel_rmse {nc:.3f}, rel L1 {rl1:.3f}, half-vs-half floor {fl:.3f}')
    assert nc < 0.15


if __name__ == '__main__':
    rng = np.random.default_rng(118_4)
    t1(rng); t2(rng); t3(rng)
    print('ALL_TESTS_PASSED')
