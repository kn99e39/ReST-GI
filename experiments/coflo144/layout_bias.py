"""Is the difference between dense states and states on a layout with reference lattices noise or an error? The same scene as
tests/test_coflo_layout_domains.py, one dense and one layout build per seed. Noise averages out over the seeds; an error stays.
Also counts how often ExitRays.bound thins the exit rays of the glass in this scene.

    python layout_bias.py [seeds] [first seed]
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coflo.transport.domain import ExitRays                             # noqa: E402
from tests.test_coflo_layout_domains import TestLayoutDomains as T      # noqa: E402

calls = dict(thin=0, bound=0, asked=0)
thin, bound = ExitRays.thin, getattr(ExitRays, "bound", None)


def counted_thin(self, *a, **k):
    calls["thin"] += 1
    return thin(self, *a, **k)


def counted_bound(self, *a, **k):
    before = calls["thin"]
    out = bound(self, *a, **k)
    calls["asked"] += 1
    calls["bound"] += calls["thin"] - before
    return out


ExitRays.thin = counted_thin
if bound:
    ExitRays.bound = counted_bound
T.setUpClass()
t, n, first = T(), int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 1000
dense, layout = [], []
for s in range(n):
    dense.append(t.states(None, seed=first + 100 * s))
    layout.append(t.states(T.full, seed=first + 100 * s))
print(f"ExitRays.bound: {'not in this code' if bound is None else str(calls['asked']) + ' calls, thinned in ' + str(calls['bound'])}", flush=True)
for name in ("q", "single", "b3"):
    d, x = (torch.stack([v[name] for v in w]) for w in (dense, layout))
    mean, diff = d.mean(0), x - d
    size = float(mean.norm())
    each = diff.flatten(1).norm(dim=1) / size
    # noise alone: the squared norm of the mean difference is the sum of the entries' variances over n
    want, got = float((diff.var(0).sum() / n).sqrt()) / size, float(diff.mean(0).norm()) / size
    other = d - mean
    seed = float((2 * other.square().sum() / (n - 1)).sqrt()) / size
    total = diff.sum((1, 2)) / mean.sum()
    print(f"{name:6s} same seed, dense to layout: {each.min():.2e} to {each.max():.2e} (mean {each.mean():.2e}); two seeds, dense: {seed:.2e} | mean of {n} "
          f"differences {got:.2e}, noise alone gives {want:.2e} | total flux, layout - dense: {total.mean():+.1e} +- {total.std() / n ** .5:.1e}", flush=True)
os._exit(0)
