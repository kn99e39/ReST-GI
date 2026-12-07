"""WL118C Stage B candidate unit tests (synthetic tensors; no scene data, no model). Exit code 1 on any failure.

  T1  the PRD denominator equals the OWN denominator when the prediction equals the target sample (same g = 0.5, same layout),
      and every loss term is then 0
  T2  the PRD denominator is detached: autograd gradient = 2 (p - t) / den_p^2 / numel per term (analytic), no term through den
  T3  stationary point under target noise (layout L = 4, N = 64, D = 64, C = 3; multiplicative heavy-tailed noise with mean 1):
      the expected PRD gradient with respect to a common output scale vanishes at the expectation (|mean dL/dlog gamma| within 3
      standard errors of 0), while the OWN loss (target-sample denominator) has a positive mean (it pushes the output down)
  T4  positivity / finiteness of the PRD denominator for strictly positive predictions with zero-target cells
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
import stab118c as S  # noqa: E402
from loss114c import own_losses  # noqa: E402

torch.manual_seed(118)
dt = torch.float64
fails = []


def check(name, ok, info=''):
    print(('PASS ' if ok else 'FAIL ') + name, info, flush=True)
    if not ok:
        fails.append(name)


L, N, D, C = 4, 64, 64, 3
a = torch.rand(L, N, D, C, dtype=dt) * 2; b = torch.rand(L, N, D, C, dtype=dt)
# T1
lp, dp = S.prd_losses(a, b, a, b); lo, do = own_losses(a, b, a, b, 0.5)
check('T1_den_equal_when_p_eq_t', bool(torch.allclose(dp, do, rtol=1e-12, atol=0)), float((dp - do).abs().max()))
check('T1_losses_zero', all(float(x) == 0.0 for x in lp))
# T2
aa, bb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
t2, th = torch.rand_like(a), torch.rand_like(b)
ls, den = S.prd_losses(aa, bb, t2, th)
sum(ls).backward()
n = a.numel()
ga = (2 * (a + b - t2 - th) / den ** 2 + 2 * (a - t2) / den ** 2) / n
gb = (2 * (a + b - t2 - th) / den ** 2 + 2 * (b - th) / den ** 2) / n
check('T2_grad_a_detached_den', bool(torch.allclose(aa.grad, ga, rtol=1e-10, atol=1e-18)), float((aa.grad - ga).abs().max()))
check('T2_grad_b_detached_den', bool(torch.allclose(bb.grad, gb, rtol=1e-10, atol=1e-18)), float((bb.grad - gb).abs().max()))
# T3
mu2 = torch.rand(L, N, D, C, dtype=dt) * torch.rand(1, N, 1, 1, dtype=dt) ** 4
muh = torch.rand(L, N, D, C, dtype=dt) * torch.rand(1, N, 1, 1, dtype=dt) ** 4
gp, go = [], []
for _ in range(400):
    noise = lambda: torch.distributions.LogNormal(-0.5 * 1.5 ** 2, 1.5).sample((L, N, D, C)).to(dt)   # mean 1, heavy tail
    s2, sh = mu2 * noise(), muh * noise()
    g = torch.ones((), dtype=dt, requires_grad=True)
    sum(S.prd_losses(mu2 * g, muh * g, s2, sh)[0]).backward(); gp.append(float(g.grad))
    g = torch.ones((), dtype=dt, requires_grad=True)
    sum(own_losses(mu2 * g, muh * g, s2, sh, 0.5)[0]).backward(); go.append(float(g.grad))
gp, go = torch.tensor(gp), torch.tensor(go)
se_p, se_o = float(gp.std() / len(gp) ** .5), float(go.std() / len(go) ** .5)
check('T3_prd_unbiased_stationary', abs(float(gp.mean())) <= 3 * se_p, f'mean {float(gp.mean()):.4g} se {se_p:.3g}')
check('T3_own_pushes_down', float(go.mean()) > 3 * se_o, f'mean {float(go.mean()):.4g} se {se_o:.3g}')
# T4
z2 = torch.zeros_like(a); z2[:, :8] = 0.0
dp4 = S.prd_den(a + 1e-30, b + 1e-30)
check('T4_den_positive_finite', bool(torch.isfinite(dp4).all() and (dp4 > 0).all()))
print('TESTS', 'FAIL' if fails else 'PASS', fails)
sys.exit(1 if fails else 0)
