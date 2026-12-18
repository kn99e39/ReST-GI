"""Fresnel, Snell and GGX visible-normal kinematics for Torch batches."""

import math

import torch

from ..geometry.convex import dot, normalize, onb


def fresnel(cos_i, eta):
    """Unpolarised Fresnel reflectance (mean of s and p; Mitsuba's dielectric formula), eta = n_t / n_i. Returns (F, cos_t)."""
    cos_t = torch.sqrt(torch.clamp(1.0 - (1.0 - cos_i * cos_i) / (eta * eta), min=0.0))
    rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    F = 0.5 * (rs * rs + rp * rp)
    F = torch.where(cos_i <= 0, torch.ones_like(F), F)
    F = torch.where((1.0 - cos_i * cos_i) >= eta * eta, torch.ones_like(F), F)    # TIR
    return torch.clamp(F, 0.0, 1.0), cos_t


def smooth_interact(d, n_out, inside, ior):
    """Both outcomes of one smooth interface interaction. Returns (w_refl, w_refr, F); w_refr is meaningless where F = 1 (TIR)."""
    cd = dot(d, n_out)
    nn = torch.where((cd < 0)[:, None], n_out, -n_out)
    cos_i = cd.abs()
    eta = (1.0 / ior) if inside else ior
    F, cos_t = fresnel(cos_i, torch.full_like(cos_i, eta))
    e = 1.0 / eta
    w_refl = d + (2.0 * cos_i)[:, None] * nn
    w_refr = e * d + (e * cos_i - cos_t)[:, None] * nn
    return normalize(w_refl), normalize(w_refr), F


def ggx_g1(cos_v, alpha):
    c2 = torch.clamp(cos_v * cos_v, min=1e-30)
    tan2 = torch.clamp((1 - c2) / c2, min=0.0)
    return 2.0 / (1.0 + torch.sqrt(1.0 + alpha * alpha * tan2))


def ggx_vndf(wi_l, alpha, u1, u2):
    """Heitz 2018 visible-normal sample for a local incident direction wi_l (z > 0 side, pointing away from the surface)."""
    vh = normalize(torch.stack([alpha * wi_l[:, 0], alpha * wi_l[:, 1], wi_l[:, 2]], -1))
    lensq = vh[:, 0] ** 2 + vh[:, 1] ** 2
    inv = torch.where(lensq > 0, 1.0 / torch.sqrt(torch.clamp(lensq, min=1e-30)), torch.zeros_like(lensq))
    T1 = torch.where((lensq > 0)[:, None], torch.stack([-vh[:, 1] * inv, vh[:, 0] * inv, torch.zeros_like(inv)], -1),
                     torch.tensor([1.0, 0, 0], dtype=wi_l.dtype, device=wi_l.device).expand_as(vh))
    T2 = torch.cross(vh, T1, dim=-1)
    r = torch.sqrt(u1); ph = 2 * math.pi * u2
    t1 = r * torch.cos(ph); t2 = r * torch.sin(ph)
    s = 0.5 * (1.0 + vh[:, 2])
    t2 = (1.0 - s) * torch.sqrt(torch.clamp(1.0 - t1 * t1, min=0.0)) + s * t2
    nh = t1[:, None] * T1 + t2[:, None] * T2 + torch.sqrt(torch.clamp(1.0 - t1 * t1 - t2 * t2, min=0.0))[:, None] * vh
    return normalize(torch.stack([alpha * nh[:, 0], alpha * nh[:, 1], torch.clamp(nh[:, 2], min=1e-12)], -1))


def rough_interact(d, n_out, inside, ior, alpha, gen):
    """One rough (GGX) interface interaction of a ray travelling along d, splitting into both continuations with one sampled
    microfacet normal. Returns (w_refl, wt_refl, w_refr, wt_refr) in world/local object frame; weights include F, G1 and the
    macro-side validity (importance transport)."""
    cd = dot(d, n_out)
    nn = torch.where((cd < 0)[:, None], n_out, -n_out)          # macro normal on the incident side
    wi = -d
    t, b = onb(nn)
    wi_l = torch.stack([dot(wi, t), dot(wi, b), dot(wi, nn)], -1)
    u = torch.rand((d.shape[0], 2), generator=gen, dtype=d.dtype, device=d.device)
    m_l = ggx_vndf(wi_l, alpha, u[:, 0], u[:, 1])
    m = normalize(t * m_l[:, 0:1] + b * m_l[:, 1:2] + nn * m_l[:, 2:3])
    eta = (1.0 / ior) if inside else ior                        # n_t / n_i
    ci = dot(wi, m)
    F, ct = fresnel(torch.clamp(ci, min=0.0), torch.full_like(ci, eta))
    w_r = normalize(-wi + (2 * ci)[:, None] * m)
    e = 1.0 / eta
    w_t = normalize(-e * wi + (e * ci - ct)[:, None] * m)
    ok = ci > 0
    r_ok = ok & (dot(w_r, nn) > 0)
    t_ok = ok & (dot(w_t, nn) < 0) & (F < 1.0)
    g_r = ggx_g1(dot(w_r, nn), alpha); g_t = ggx_g1(dot(w_t, nn), alpha)
    wt_r = torch.where(r_ok, F * g_r, torch.zeros_like(F))
    wt_t = torch.where(t_ok, (1.0 - F) * g_t, torch.zeros_like(F))
    return w_r, wt_r, w_t, wt_t
