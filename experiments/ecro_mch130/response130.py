"""WL130 medium-aware boundary response K (one interface interaction of a batch of incident atoms; object-local, linear in flux).

State coordinate z = (boundary = (domain, face), side, medium, x, omega). An incident atom travels along d towards the boundary point
x of face f; side = exterior (incident from air, inside = False) or interior (incident from the medium, inside = True). One
interaction returns the two branches of the common response interface

    [b_ext]   [K_ee  K_ei] [e_ext]        K_ee exterior reflection        K_ie exterior -> interior transmission
    [b_int] = [K_ie  K_ii] [e_int]        K_ii interior reflection        K_ei interior -> exterior transmission

as (w_r, wt_r, w_t, wt_t, tir): the reflected continuation stays on the incident side, the transmitted one changes side (and
medium). Weights are flux throughputs (importance transport; no eta^2 radiance factor, WL128 convention); 1 - wt_r - wt_t is
masked (rough interfaces). Every response is linear in the incident flux: its parameters depend on (cos_i, side, material) only.

Implementations (same interface, same composition and coupling code):
  PhysK   exact interface physics (WL128 optics128: unpolarised Fresnel / Snell / TIR; GGX VNDF splitting for rough interfaces)
  LearnK  learned H2 boundary response (material-specific network, shared by all fixtures of the material and by all four
          blocks through the side input): K_theta,b(w_o | w_i) = tau_theta,b(cos_i, side) * lobe_theta,b(w_o | warp_b(w_i)),
          b in {R, T}. Structural prior (known kinematics, not learned): warp_R = mirror, warp_T = Snell direction, TIR
          classification of a smooth interface (no transmitted branch). Learned: throughputs (Fresnel, TIR transition, masking) with
          passivity by construction (tau_R + tau_T = total <= 1), and for rough materials the branch-conditional distribution of
          the effective facet slope (an elliptical bivariate Student-t in the slope plane of the macro normal: learned location,
          scales and tail index per branch); the outgoing direction is the mirror / Snell direction about the sampled facet
          normal (kinematic prior). Smooth materials are singular (no lobe).
  PriorK  structural-prior control C4: same warp / TIR prior, constant throughput tau_R = F(normal incidence), tau_T = 1 - tau_R,
          singular lobe
Opaque boundaries (WL126D H2 Sender) are wrapped in opaque130.OpaqueK: no interior side, no transmitted branch.
"""
import math
import torch
import torch.nn as nn

import optics128 as O

DT, DEV = O.DT, O.DEV
NOCT = 4
BLOCK = 4096                       # fixed-shape evaluation blocks (batch-invariant float32 GEMMs -> exact superposition)


# ------------------------------------------------------------------------------------------------ structural prior (kinematics)
def prior(d, n_out, inside, ior):
    """Incident-side normal nn, cos_i, eta = n_t / n_i, mirror direction, Snell direction (tangent direction under TIR), cos_t
    (0 under TIR) and the TIR flag."""
    cd = O.dot(d, n_out)
    nn = torch.where((cd < 0)[:, None], n_out, -n_out)
    cos_i = cd.abs().clamp(max=1.0)
    eta = (1.0 / ior) if inside else ior
    sin_t2 = (1.0 - cos_i * cos_i) / (eta * eta)
    tir = sin_t2 >= 1.0
    cos_t = torch.sqrt(torch.clamp(1.0 - sin_t2, min=0.0))
    e = 1.0 / eta
    w_m = O.normalize(d + (2.0 * cos_i)[:, None] * nn)
    w_s = O.normalize(e * d + (e * cos_i - cos_t)[:, None] * nn)
    return nn, cos_i, w_m, w_s, cos_t, tir


def slope_frame(nn, d):
    """Tangent basis of the macro surface: e1 in the plane of incidence (towards the incident side), e2 = nn x e1."""
    wi = -d
    tng = wi - O.dot(wi, nn)[:, None] * nn
    lt = torch.linalg.norm(tng, dim=-1)
    t, _ = O.onb(nn)
    e1 = torch.where((lt > 1e-9)[:, None], tng / lt.clamp(min=1e-30)[:, None], t)
    e2 = torch.cross(nn, e1, dim=-1)
    return e1, e2


def slopes(m, nn, e1, e2):
    c = O.dot(m, nn)
    return O.dot(m, e1) / c, O.dot(m, e2) / c


NRETRY = 8                     # facet resampling attempts per branch sample (LearnK)


def facet_dirs(d, m, eta):
    """Mirror and Snell directions of d about facet normal m (m on the incident side); returns (w_r, w_t, ok_t, ci)."""
    ci = -O.dot(d, m)
    w_r = O.normalize(d + (2 * ci)[:, None] * m)
    e = 1.0 / eta
    ct2 = 1.0 - e * e * (1.0 - ci * ci)
    ct = torch.sqrt(torch.clamp(ct2, min=0.0))
    w_t = O.normalize(e * d + (e * ci - ct)[:, None] * m)
    return w_r, w_t, ct2 > 0, ci


def student2(u1, u2, nu):
    """Radius / angle sample of the isotropic bivariate Student-t (P(|z| > r) = (1 + r^2 / nu)^(-nu / 2))."""
    r = torch.sqrt(nu * (torch.clamp(1.0 - u1, min=1e-300) ** (-2.0 / nu) - 1.0))
    ph = 2 * math.pi * u2
    return r * torch.cos(ph), r * torch.sin(ph)


def student2_logpdf(z1, z2, nu):
    return (torch.lgamma((nu + 2) / 2) - torch.lgamma(nu / 2) - torch.log(nu * math.pi)
            - (nu + 2) / 2 * torch.log1p((z1 * z1 + z2 * z2) / nu))


# ------------------------------------------------------------------------------------------------ physical response
class PhysK:
    """Exact interface physics (WL128 optics128.smooth_interact / rough_interact, unchanged)."""
    name = 'phys'

    def __init__(self, dom):
        self.dom = dom

    def interact(self, d, n_out, inside, gen):
        dom = self.dom
        if dom.alpha > 0:
            w_r, wt_r, w_t, wt_t = O.rough_interact(d, n_out, inside, dom.ior, dom.alpha, gen)
            return w_r, wt_r, w_t, wt_t, torch.zeros_like(wt_r, dtype=torch.bool)
        w_r, w_t, F = O.smooth_interact(d, n_out, inside, dom.ior)
        return w_r, F, w_t, 1.0 - F, F >= 1.0


class PriorK:
    """C4 structural-prior control: mirror / Snell warp and TIR classification only; constant throughput."""
    name = 'prior'

    def __init__(self, dom):
        self.dom = dom
        self.F0 = ((dom.ior - 1.0) / (dom.ior + 1.0)) ** 2

    def interact(self, d, n_out, inside, gen):
        nn, cos_i, w_m, w_s, cos_t, tir = prior(d, n_out, inside, self.dom.ior)
        tr = torch.where(tir, torch.ones_like(cos_i), torch.full_like(cos_i, self.F0))
        return w_m, tr, w_s, 1.0 - tr, tir


# ------------------------------------------------------------------------------------------------ learned response
def features(cos_i, side, cos_t, tir):
    s = torch.sqrt(torch.clamp(1.0 - cos_i * cos_i, min=0.0))
    base = [cos_i, side, cos_t, tir.to(cos_i.dtype), s]
    for v in (cos_i, cos_t):
        for l in range(NOCT):
            a = (2.0 ** l) * math.pi * v
            base += [torch.sin(a), torch.cos(a)]
    return torch.stack(base, -1).float()


NFEAT = 5 + 2 * 2 * NOCT


class Net(nn.Module):
    """tau_theta and lobe_theta of one material. Outputs: total, split (smooth: 2); rough: + (mu1, mu2, lsig1, lsig2, lnu) per
    branch (facet-slope location, log scales, tail index nu = 1 + softplus(lnu))."""

    def __init__(self, rough, hid=64, nlay=3):
        super().__init__()
        self.rough = bool(rough)
        self.nout = 2 + (10 if rough else 0)
        layers, d = [], NFEAT
        for _ in range(nlay):
            layers += [nn.Linear(d, hid), nn.SiLU()]
            d = hid
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hid, self.nout)

    def forward(self, x):
        return self.head(self.body(x))

    def eval_fixed(self, x, block=BLOCK):
        """Row-wise batch-invariant evaluation: zero-padded fixed-shape blocks (one GEMM shape for every call)."""
        n = x.shape[0]
        nb = (n + block - 1) // block
        if nb == 0:
            return torch.zeros((0, self.nout), dtype=torch.float32, device=x.device)
        xp = torch.zeros((nb * block, x.shape[1]), dtype=x.dtype, device=x.device)
        xp[:n] = x
        out = torch.empty((nb * block, self.nout), dtype=torch.float32, device=x.device)
        for b in range(nb):
            out[b * block:(b + 1) * block] = self(xp[b * block:(b + 1) * block])
        return out[:n]


def decode_out(y, tir, rough):
    """Network outputs -> (tau_R, tau_T, lobe dict). Passive by construction; smooth TIR has no transmitted branch."""
    total = torch.sigmoid(y[:, 0])
    split = torch.sigmoid(y[:, 1])
    if not rough:
        split = torch.where(tir, torch.ones_like(split), split)
    tr = total * split
    tt = total * (1.0 - split)
    lob = None
    if rough:
        lob = {}
        for k, o in (('r', 2), ('t', 7)):
            lob[f'mu_{k}'] = y[:, o:o + 2] * 0.1
            lob[f'ls_{k}'] = y[:, o + 2:o + 4] - 2.5
            lob[f'nu_{k}'] = 1.0 + torch.nn.functional.softplus(y[:, o + 4] + 1.0)
    return tr, tt, lob


class LearnK:
    """Learned medium-aware boundary response (frozen network of one material)."""
    name = 'learn'

    def __init__(self, dom, net):
        self.dom, self.net = dom, net.eval()
        assert self.net.rough == (dom.alpha > 0), 'material class of the network differs from the domain'

    @torch.no_grad()
    def params(self, d, n_out, inside):
        nn_, cos_i, w_m, w_s, cos_t, tir = prior(d, n_out, inside, self.dom.ior)
        side = torch.full_like(cos_i, -1.0 if inside else 1.0)
        y = self.net.eval_fixed(features(cos_i, side, cos_t, tir))
        tr, tt, lob = decode_out(y, tir, self.net.rough)
        return nn_, w_m, w_s, tir, tr.double(), tt.double(), lob

    @torch.no_grad()
    def interact(self, d, n_out, inside, gen):
        nn_, w_m, w_s, tir, tr, tt, lob = self.params(d, n_out, inside)
        if lob is None:
            return w_m, tr, w_s, tt, tir
        eta = (1.0 / self.dom.ior) if inside else self.dom.ior
        u = torch.rand((d.shape[0], 4), generator=gen, dtype=DT, device=d.device)
        e1, e2 = slope_frame(nn_, d)
        out = []
        for k, (a, b), w0, sgn in (('r', (0, 1), w_m, +1), ('t', (2, 3), w_s, -1)):
            nu = lob[f'nu_{k}'].double(); mu = lob[f'mu_{k}'].double(); sg = lob[f'ls_{k}'].double().exp()
            ua, ub = u[:, a], u[:, b]
            w = w0.clone()
            todo = torch.ones(d.shape[0], dtype=torch.bool, device=d.device)
            for it in range(NRETRY):
                # facet sample of the branch lobe; a facet that cannot produce the branch (back-facing, or facet-level TIR for the
                # transmitted branch) is resampled: the branch direction distribution is conditioned on the branch, as in the
                # physical VNDF estimator (whose transmitted samples come only from transmitting facets)
                if it > 0:
                    n_t = int(todo.sum())
                    if n_t == 0:
                        break
                    ur = torch.rand((n_t, 2), generator=gen, dtype=DT, device=d.device)
                    ua = ua.clone(); ub = ub.clone(); ua[todo] = ur[:, 0]; ub[todo] = ur[:, 1]
                z1, z2 = student2(ua, ub, nu)
                s1 = mu[:, 0] + sg[:, 0] * z1; s2 = mu[:, 1] + sg[:, 1] * z2
                m = O.normalize(nn_ + s1[:, None] * e1 + s2[:, None] * e2)
                w_r, w_t, ok_t, ci = facet_dirs(d, m, eta)
                ok = (ci > 0) & (ok_t if k == 't' else torch.ones_like(ok_t))
                acc = todo & ok
                w = torch.where(acc[:, None], w_r if k == 'r' else w_t, w)
                todo = todo & ~ok
            # rows still without a valid facet after NRETRY samples keep the macro prior direction (counted in tests)
            c = O.dot(w, nn_)
            bad = (c * sgn) < 0                                            # a sample on the wrong side is mirrored back
            out.append(torch.where(bad[:, None], w - 2 * c[:, None] * nn_, w))
        return out[0], tr, out[1], tt, torch.zeros_like(tir)


def make(kind, dom, net=None):
    return {'phys': PhysK, 'prior': PriorK}[kind](dom) if kind != 'learn' else LearnK(dom, net)
