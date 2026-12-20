"""ER closure in torch: decode of a compiler's raw output, evaluation for training losses, and the compiled state.

Ported from the WL80C-WL83 closure code (experiments/fnto_compiled80c/closure80c.py, fnto_compiled81/closure81.py,
fnto_compiled82/closure82.py, fnto_compiled83/closure83.py and closure83_dr.compiled_state), same equations and layout;
the Dr.Jit runtime that executes the compiled state is coflo.materials.er.

Raw layout z [B, 64]:
  z[:, 0:21]   7 x (log-alpha_u, log-alpha_v, F0) pre-activations, alpha in [0.004, 1] (log-sigmoid)
  z[:, 21:48]  3 x 9 lambda logits; 'cert': softmax over 8 lobes + absorption per channel (sum_r lambda_rc <= 1)
  z[:, 48:63]  attenuation knots s_c(mu_j) (sigmoid), mu_j in KNOTS          (arm ER)
  z[:, 63]     effective coat index eta = 1 + (ETA_MAX - 1) sigmoid(z)        (arm ER)

Lobes: Lambert lobe 0; GGX lobes 1..3 = OUTER group, 4..7 = INNER group (lam index = 1 + GGX index).
  C0:  f = lam_0 / pi + sum_r lam_r g_r(wi, wo)
  ER:  f = sum_outer lam_r g_r + s(mu_i) s(mu_o) [lam_0 / pi + eta^-2 sum_inner lam_r g_r(t(wi), t(wo))]
g_r is the horizon-safe anisotropic GGX lobe F D / (2 (cos_o sqrt(cos_i^2 + t_i) + cos_i sqrt(cos_o^2 + t_o))); t(w) is
the direction refracted into the coat in the cancellation-free form sqrt(max(eta^2 - 1, 0) + w_z^2) / eta (WL83).
Every closure is passive ('cert') and reciprocal by construction.
"""

import math

import numpy as np
import torch

EPS = 1e-7
R_LOBES, N_GGX = 8, 7
N_RAW = 64
ALPHA_MIN, ALPHA_MAX = 0.004, 1.0
LOG_AMIN, LOG_AMAX = math.log(ALPHA_MIN), math.log(ALPHA_MAX)
KNOTS = torch.tensor([0.0, 0.15, 0.4, 0.7, 1.0], dtype=torch.float64)
ETA_MAX = 2.5
OUTER = [0, 1, 2]
INNER = [3, 4, 5, 6]
ARMS = ("C0", "ER")


def decode(arm, z):
    """Raw [B, 64] -> dict(lam [B, 3, 8], au / av / f0 [B, 7], and for ER s [B, 3, 5], eta [B])."""
    g = z[:, :3 * N_GGX].reshape(-1, N_GGX, 3)
    p = dict(au=torch.exp(LOG_AMIN + torch.sigmoid(g[..., 0]) * (LOG_AMAX - LOG_AMIN)),
             av=torch.exp(LOG_AMIN + torch.sigmoid(g[..., 1]) * (LOG_AMAX - LOG_AMIN)),
             f0=torch.sigmoid(g[..., 2]),
             lam=torch.softmax(z[:, 3 * N_GGX:48].reshape(-1, 3, R_LOBES + 1), -1)[..., :R_LOBES])
    if arm == "ER":
        p["s"] = torch.sigmoid(z[:, 48:63]).reshape(-1, 3, len(KNOTS))
        p["eta"] = 1.0 + (ETA_MAX - 1.0) * torch.sigmoid(z[:, 63])
    elif arm != "C0":
        raise ValueError(arm)
    return p


def init_raw():
    """Initial raw output: log-spaced isotropic alphas 0.01 .. 0.8, F0 = 0.5, lambda = 1/9 per slot, s = 0.953, eta = 1.5."""
    b = torch.zeros(N_RAW)
    a = torch.exp(torch.linspace(math.log(0.01), math.log(0.8), N_GGX))
    s = (torch.log(a) - LOG_AMIN) / (LOG_AMAX - LOG_AMIN)
    g = b[:3 * N_GGX].view(N_GGX, 3)
    g[:, 0] = torch.log(s / (1 - s))
    g[:, 1] = g[:, 0]
    b[48:63] = 3.0
    b[63] = math.log((0.5 / (ETA_MAX - 1.0)) / (1 - 0.5 / (ETA_MAX - 1.0)))
    return b


def gather(p, idx):
    return {k: v[idx] for k, v in p.items()}


def _interp(s, mu):
    k = KNOTS.to(mu.device, mu.dtype)
    m = mu.clamp(0, 1)
    j = torch.bucketize(m, k[1:-1], right=True)
    t = (m - k[j]) / (k[j + 1] - k[j])
    jj = j[:, None, None].expand(-1, 3, 1)
    s0 = torch.gather(s, 2, jj)[..., 0]
    s1 = torch.gather(s, 2, jj + 1)[..., 0]
    return s0 + (s1 - s0) * t[:, None]


def _refract_up(w, eta):
    tz = torch.sqrt((eta * eta - 1).clamp_min(0) + w[:, 2].clamp_min(0) ** 2) / eta
    return torch.stack([w[:, 0] / eta, w[:, 1] / eta, tz], 1)


def _lobes(au, av, f0, wi, wo):
    ci, co = wi[:, 2], wo[:, 2]
    valid = (ci > EPS) & (co > EPS)
    hs = wi + wo
    hn = torch.linalg.norm(hs, dim=1, keepdim=True)
    valid = valid & (hn[:, 0] > 1e-6)
    h = hs / hn.clamp_min(1e-6)
    den = h[:, 0:1] ** 2 / au ** 2 + h[:, 1:2] ** 2 / av ** 2 + h[:, 2:3] ** 2
    D = 1.0 / (math.pi * au * av * den ** 2)
    ci_, co_ = ci.clamp_min(0)[:, None], co.clamp_min(0)[:, None]
    ti = au ** 2 * wi[:, 0:1] ** 2 + av ** 2 * wi[:, 1:2] ** 2
    to = au ** 2 * wo[:, 0:1] ** 2 + av ** 2 * wo[:, 1:2] ** 2
    den2 = 2 * (co_ * torch.sqrt(ci_ ** 2 + ti) + ci_ * torch.sqrt(co_ ** 2 + to))
    c = (wi * h).sum(1, keepdim=True).clamp(0, 1)
    F = f0 + (1 - f0) * (1 - c) ** 5
    return F * D / den2.clamp_min(1e-30), valid


def evaluate(arm, p, wi, wo):
    """f cos(theta_o) [N, 3] for lanes with gathered parameters p; wi, wo [N, 3] in the local frame (z = normal)."""
    co_ = wo[:, 2].clamp_min(0)[:, None]
    lam = p["lam"]
    if arm == "C0":
        f, valid = _lobes(p["au"], p["av"], p["f0"], wi, wo)
        out = lam[:, :, 0] * (co_ / math.pi) + torch.einsum("ncr,nr->nc", lam[:, :, 1:], f * co_)
        return torch.where(valid[:, None], out, torch.zeros_like(out))
    fo, valid = _lobes(p["au"][:, OUTER], p["av"][:, OUTER], p["f0"][:, OUTER], wi, wo)
    outer = torch.einsum("ncr,nr->nc", lam[:, :, 1:4], fo * co_)
    eta = p["eta"]
    fi, _ = _lobes(p["au"][:, INNER], p["av"][:, INNER], p["f0"][:, INNER], _refract_up(wi, eta), _refract_up(wo, eta))
    fi = fi / (eta * eta)[:, None]
    inner = lam[:, :, 0] * (co_ / math.pi) + torch.einsum("ncr,nr->nc", lam[:, :, 4:8], fi * co_)
    out = outer + _interp(p["s"], wi[:, 2]) * _interp(p["s"], wo[:, 2]) * inner
    return torch.where(valid[:, None], out, torch.zeros_like(out))


def sampling_probs(p):
    """Lobe selection probabilities (WL80C rule): mean_c lambda_rc w_r, w_0 = 1, w_r = F0_r + (1 - F0_r) / 21."""
    lam = p["lam"].mean(1)
    w = torch.cat([torch.ones_like(p["f0"][:, :1]), p["f0"] + (1 - p["f0"]) / 21.0], 1)
    s = lam * w
    tot = s.sum(1, keepdim=True)
    return torch.where(tot > 0, s / tot.clamp_min(1e-30), torch.full_like(s, 1.0 / R_LOBES))


def compiled_state(p):
    """Decoded parameters -> numpy [M, 69], the layout coflo.materials.er executes (C0: s = 1, eta = 1)."""
    M = p["lam"].shape[0]
    dev = p["lam"].device
    s = p["s"].reshape(M, 15) if "s" in p else torch.ones(M, 15, device=dev)
    eta = p["eta"].reshape(M, 1) if "eta" in p else torch.ones(M, 1, device=dev)
    st = torch.cat([p["lam"].reshape(M, 24), p["au"], p["av"], p["f0"], sampling_probs(p), s, eta], 1)
    return st.detach().cpu().numpy().astype(np.float32)


def group_terms(pred, f, w, n_wo):
    """WL82 directional metric per incident direction: pred, f [L, 3] (f cos at importance-sampled wo), w [L] (1 / (q
    n_wo)), lanes grouped by incident direction in runs of n_wo. Returns dict of [G] tensors: e1 (normalised L1 of the
    directional response), e2 (normalised albedo error), metric = e1 + e2."""
    G = pred.shape[0] // n_wo
    P, Fr, W = pred.view(G, n_wo, 3), f.view(G, n_wo, 3), w.view(G, n_wo, 1)
    a_cl, a_ref = (P * W).sum(1), (Fr * W).sum(1)
    den = a_ref.sum(1).clamp_min(1e-12)
    e1 = ((P - Fr).abs() * W).sum((1, 2)) / den
    e2 = (a_cl - a_ref).abs().sum(1) / den
    return dict(metric=e1 + e2, e1=e1, e2=e2, albedo_ref=a_ref, albedo=a_cl)
