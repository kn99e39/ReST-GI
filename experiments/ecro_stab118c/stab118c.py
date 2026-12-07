"""WL118C Stage B frozen candidate: PRD, the prediction-referenced OWN denominator (training-only; generator, representation, targets,
inference and runtime unchanged).

Attributed mechanism (Stage A): the VDEN OWN loss divides every (light, patch, channel) error by a denominator computed from the SAME
noisy target sample, den = mean_d t + g mean t[l]. On BMW27's heavy-tailed 64-spp targets this weighting is strongly correlated with
the target noise: an unbiased, independent estimate of the expectation (the other validation half) has its OWN-optimal scale at
gamma* = 0.0007 (bin-mean estimate 0.005), and the zero output has a lower loss than the expectation; on LR3 gamma* = 0.95-1.00. The
training loss's minimum is therefore pulled to (near) zero output on BMW27, the generator's coherent trunk common mode carries the
descent, and once the multiplicative softplus output is near zero the restoring gradient is proportional to the output and vanishes.

Candidate (one mechanism): the same three OWN terms (whole, single, global; same g = 0.5) with the denominator computed from the
detached prediction p = a + b instead of the target sample:
    den_p[l,n,c] = stopgrad( mean_d p[l,n,d,c] + g * mean_{n,d,c} p[l] )
    loss = mean(((a + b - t) / den_p)^2) + mean(((a - t2) / den_p)^2) + mean(((b - th) / den_p)^2)
Because den_p does not depend on the target sample, the expected gradient vanishes at p = E[t] (unbiased stationary point), and for
p << t the gradient through a softplus in its exponential regime grows like t / p instead of vanishing. The target, the three terms,
their equal weights and g are unchanged. What it changes / may remove: which cells dominate a step (weights follow the current
prediction, not the noisy sample, so a firefly in the target is no longer damped by its own denominator: larger gradient variance),
and the early-training weighting on LR3. Nothing in the generator's information or expressivity changes.

No generator arm is defined (ARMS = ()): train118c runs the unchanged model86 generator.
"""
import torch

ARMS = ()
LOSS_ARMS = ('prd',)
GFLOOR = 0.5


def init_arm(model, arm):
    return None


def round_update(model, l, u, t, arm):
    raise KeyError(arm)


def head_input(t, arm):
    raise KeyError(arm)


def prd_den(a, b, g=GFLOOR):
    p = (a + b).detach()
    return p.mean(2, keepdim=True) + g * p.mean(dim=(1, 2, 3), keepdim=True)


def prd_losses(a, b, t2, th, g=GFLOOR):
    t = t2 + th
    den = prd_den(a, b, g)
    return [(((a + b - t) / den) ** 2).mean(), (((a - t2) / den) ** 2).mean(), (((b - th) / den) ** 2).mean()], den
