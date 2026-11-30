"""WL114C OWN loss (WL92A / train102), with the global floor of the denominator as the only parameter.

Tensor layout (model86.apply and the LR3 dataset): (L lights = 4, N patches = 8,051, D direction bins = 64, C = 3 RGB).

    t          = t2 + th                                          (single + global target)
    den[l,n,c] = mean_d t[l,n,d,c]  +  g * mean_{n,d,c} t[l]      (patch / channel mean over the 64 bins
                                                                   + g x the light's mean over the whole table)
    losses     = mean_{l,n,d,c} ((a + b - t) / den)^2,  mean ((a - t2) / den)^2,  mean ((b - th) / den)^2
    loss       = sum of the three

g = 0.05 is train102 (WL102 / WL114A, the historical baseline); g = 0.5 is WL114B's VDEN. Nothing else differs. A (light, patch,
channel) whose target is zero in every bin has den = g * mean(t[l]): its squared prediction is weighted by 1 / (g mean t[l])^2,
i.e. 400 / (mean t[l])^2 with g = 0.05 and 4 / (mean t[l])^2 with g = 0.5. Such cells stay supervised toward zero under both g.
For a patch whose mean m >> g mean(t[l]) the weight is ~1 / m^2 under both g (relative error), so the floor only changes how much
weight patches dimmer than ~g x the light's mean receive.
"""
import torch


def own_den(t, gfloor):
    return t.mean(2, keepdim=True) + gfloor * t.mean(dim=(1, 2, 3), keepdim=True)


def own_losses(a, b, t2, th, gfloor):
    t = t2 + th
    den = own_den(t, gfloor)
    return [(((a + b - t) / den) ** 2).mean(), (((a - t2) / den) ** 2).mean(), (((b - th) / den) ** 2).mean()], den
