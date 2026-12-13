"""WL128 optics: object-local convex dielectric optical domains and exact boundary-to-boundary transport (torch, float64).

Optical domain contract (object-local coordinates; a rigid transform (R, t) maps local -> world: x_w = R x + t):
  * A domain is a convex region bounded by planar faces ('plane', n, d: inside where n.x <= d) and/or spherical faces ('ball', c, r).
    Face index = constraint index. Boundary identity = (domain, face); the local outward normal is evaluated at the actual hit point.
  * Media: exterior air (n = 1), interior medium (ior, Beer absorption sigma_a [1/m] per RGB channel). Each interface carries the
    (outside, inside) medium pair; nothing is keyed by object identity.
  * Smooth interface physics = Mitsuba's unpolarised Fresnel / Snell (geom121.fresnel / interact, imported unchanged). Flux
    (importance) transport: refraction conserves flux x (1 - F); no eta^2 radiance factor is applied to flux.
  * Exact smooth response of one entering ray: branch 'R' (external reflection, 1 delta event) and branches T R^k T, k = number of
    internal reflections (k + 2 delta events), with Beer attenuation along every internal chord. Energy closure per input:
    sum(tau) + absorbed + trapped (still inside after KMAX) + lost (numerical) = 1 per channel.
  * Rough interfaces (GGX, isotropic alpha): splitting estimator; one visible-normal sample m per interaction serves both the reflected
    (weight F(m) G1(o)) and the refracted (weight (1 - F(m)) G1(o)) continuation (importance transport, no eta^2 factor).
"""
import math, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_rc121'))
import geom121 as G  # noqa: E402  (unchanged WL121 analytic module: fresnel, interact, room, light, camera)

# geom121 enables torch deterministic algorithms for its EM fits. WL128 estimates are Monte Carlo sums and do not need bitwise
# reproducible atomic accumulation; the deterministic (sort-based) index_add_ dominated the lattice-projection arms in development
# (profiled: radix sort 48 % of CUDA time). Accumulation order then varies at ~1e-16 relative between runs.
torch.use_deterministic_algorithms(False)

DT = G.DT
DEV = G.DEV
EPS = 1e-9
t3 = G.t3
dot, normalize, onb = G.dot, G.normalize, G.onb


def vdot(x, a):
    """x [..., 3] . a [3] elementwise (float64 GEMV runs on emulated tensor-core kernels on GeForce cards and dominated profiles)."""
    return x[..., 0] * a[0] + x[..., 1] * a[1] + x[..., 2] * a[2]


def mat3(x, M):
    """x [..., 3] @ M [3, 3] elementwise."""
    return x[..., 0:1] * M[0] + x[..., 1:2] * M[1] + x[..., 2:3] * M[2]


# ------------------------------------------------------------------------------------------------ rigid transforms
def rot_y(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


class Rigid:
    def __init__(self, R=None, t=(0, 0, 0)):
        self.R = np.eye(3) if R is None else np.asarray(R, np.float64)
        self.t = np.asarray(t, np.float64)
        self.Rt = t3(self.R); self.tt = t3(self.t); self.RtT = self.Rt.T.contiguous()

    def to_world_p(self, p):
        return mat3(p, self.RtT) + self.tt

    def to_world_d(self, d):
        return mat3(d, self.RtT)

    def to_local_p(self, p):
        return mat3(p - self.tt, self.Rt)

    def to_local_d(self, d):
        return mat3(d, self.Rt)

    def ident(self):
        return {'R': self.R.round(12).tolist(), 't': self.t.round(12).tolist()}


# ------------------------------------------------------------------------------------------------ convex optical domain
class Domain:
    """Convex dielectric optical domain in object-local coordinates."""

    def __init__(self, name, cons, ior=1.5, sigma_a=(0.0, 0.0, 0.0), alpha=0.0, faces=None):
        self.name = name
        self.cons = []
        for k, a, b in cons:
            if k == 'plane':
                n = np.asarray(a, np.float64); n = n / np.linalg.norm(n)
                self.cons.append(('plane', t3(n), float(b)))
            else:
                self.cons.append(('ball', t3(a), float(b)))
        self.ior = float(ior)
        self.sigma_a = t3(sigma_a)
        self.alpha = float(alpha)
        self.faces = faces or [f'f{i}' for i in range(len(cons))]
        self.media = {'outside': {'name': 'air', 'ior': 1.0, 'sigma_a': [0.0] * 3},
                      'inside': {'name': f'{name}_glass', 'ior': self.ior, 'sigma_a': [float(v) for v in sigma_a]}}

    def ident(self):
        return {'name': self.name, 'ior': self.ior, 'sigma_a': self.sigma_a.tolist(), 'alpha': self.alpha,
                'cons': [(k, a.tolist(), b) for k, a, b in self.cons], 'faces': self.faces, 'media': self.media}

    def bounds(self, o, d):
        lo, hi = [], []
        inf = torch.full_like(o[:, 0], math.inf)
        for k, a, b in self.cons:
            if k == 'plane':
                nd = vdot(d, a); no = vdot(o, a)
                tt = (b - no) / torch.where(nd != 0, nd, torch.ones_like(nd))
                inside = no <= b
                l = torch.where(nd < 0, tt, torch.where(nd > 0, -inf, torch.where(inside, -inf, inf)))
                h = torch.where(nd > 0, tt, torch.where(nd < 0, inf, torch.where(inside, inf, -inf)))
            else:
                q = o - a
                l, h = G._roots(torch.ones_like(q[:, 0]), dot(q, d), dot(q, q) - b * b)
            lo.append(l); hi.append(h)
        return torch.stack(lo, 1), torch.stack(hi, 1)

    def enter(self, o, d):
        """First entry of rays from outside: (hit mask, t, face)."""
        lo, hi = self.bounds(o, d)
        t, f = lo.max(1)
        return torch.isfinite(t) & (t > EPS) & (t < hi.min(1).values), t, f

    def leave(self, o, d):
        """Exit of rays travelling inside from a boundary point: (t, face)."""
        _, hi = self.bounds(o, d)
        hi = torch.where(hi > 1e-7, hi, torch.full_like(hi, math.inf))
        t, f = hi.min(1)
        return t, f

    def normal(self, p, f):
        n = torch.zeros_like(p)
        for i, (k, a, b) in enumerate(self.cons):
            m = f == i
            if m.any():
                n[m] = a.expand(int(m.sum()), 3) if k == 'plane' else p[m] - a
        return normalize(n)

    def inside(self, p, tol=1e-9):
        ok = torch.ones_like(p[:, 0], dtype=torch.bool)
        for k, a, b in self.cons:
            ok &= (vdot(p, a) <= b + tol) if k == 'plane' else (dot(p - a, p - a) <= (b + tol) ** 2)
        return ok


# ------------------------------------------------------------------------------------------------ fixtures (object-local)
R_SPH = G.R_SPH                     # 0.30 m (D01 S / R)
SLAB_HALF = (0.40, 0.02, 0.30)      # D01 L slab
PRISM_A, PRISM_LEN = 0.30, 0.40     # right-isosceles prism: legs 0.30 m, length 0.40 m
PRISM_SIGMA = (0.4, 1.2, 3.0)       # tinted glass, Beer absorption [1/m] (R, G, B)
RSPH_ALPHA = 0.10                   # D01 R: roughdielectric GGX alpha 0.1


def sphere_domain(name='SPH', alpha=0.0):
    return Domain(name, [('ball', (0, 0, 0), R_SPH)], alpha=alpha, faces=['sphere'])


def slab_domain():
    hx, hy, hz = SLAB_HALF
    cons = [('plane', (1, 0, 0), hx), ('plane', (-1, 0, 0), hx), ('plane', (0, 1, 0), hy), ('plane', (0, -1, 0), hy),
            ('plane', (0, 0, 1), hz), ('plane', (0, 0, -1), hz)]
    return Domain('SLAB', cons, faces=['+x', '-x', 'top', 'bottom', '+z', '-z'])


def prism_vertices():
    """Right-isosceles triangle cross-section (x, y) with the right angle at the origin, centred on its centroid."""
    a = PRISM_A
    V = np.array([[0, 0], [a, 0], [0, a]], np.float64)
    return V - V.mean(0)


def prism_domain():
    a, l = PRISM_A, PRISM_LEN
    c = np.array([a / 3, a / 3, 0.0])
    raw = [((0, -1, 0), 0.0), ((-1, 0, 0), 0.0), ((1, 1, 0), a / math.sqrt(2)), ((0, 0, 1), l / 2), ((0, 0, -1), l / 2)]
    cons = []
    for n, d in raw:
        n = np.asarray(n, np.float64); nn = n / np.linalg.norm(n)
        cons.append(('plane', nn, d * (np.linalg.norm(n) / np.linalg.norm(n)) - nn @ c))
    return Domain('PRISM', cons, sigma_a=PRISM_SIGMA, faces=['leg_bottom', 'leg_left', 'hypotenuse', '+z_cap', '-z_cap'])


def domain_by_name(name):
    return {'SPH': lambda: sphere_domain('SPH'), 'RSPH': lambda: sphere_domain('RSPH', RSPH_ALPHA), 'SLAB': slab_domain,
            'PRISM': prism_domain}[name]()


# ------------------------------------------------------------------------------------------------ interfaces
def smooth_interact(d, n_out, inside, ior):
    """geom121.interact: (w_refl, w_refr, F) for one smooth interface interaction (F = 1 under TIR)."""
    return G.interact(d, n_out, inside, ior)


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
                     torch.tensor([1.0, 0, 0], dtype=DT, device=wi_l.device).expand_as(vh))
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
    u = torch.rand((d.shape[0], 2), generator=gen, dtype=DT, device=d.device)
    m_l = ggx_vndf(wi_l, alpha, u[:, 0], u[:, 1])
    m = normalize(t * m_l[:, 0:1] + b * m_l[:, 1:2] + nn * m_l[:, 2:3])
    eta = (1.0 / ior) if inside else ior                        # n_t / n_i
    ci = dot(wi, m)
    F, ct = G.fresnel(torch.clamp(ci, min=0.0), torch.full_like(ci, eta))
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


# ------------------------------------------------------------------------------------------------ exact boundary-to-boundary response
class Exits:
    """Exit branches of a batch of entering rays (object-local). Lists indexed by branch b: 0 = 'R' (external reflection),
    1 + k = T R^k T. Per branch: origin o [n, 3], direction w [n, 3], tau [n, 3] (RGB), face [n], path length [n], tir count [n]."""

    def __init__(self, cb=None):
        self.o, self.w, self.tau, self.face, self.plen, self.ntir = [], [], [], [], [], []
        self.trapped = None; self.lost = None; self.absorbed = None; self.masked = None; self.kmax = 0
        self.cb = cb; self.nb = 0          # streaming mode: cb(branch, o, w, tau, face, plen, ntir) instead of storing

    def add(self, o, w, tau, face, plen, ntir):
        if self.cb is not None:
            self.cb(self.nb, o, w, tau, face, plen, ntir)
        else:
            self.o.append(o); self.w.append(w); self.tau.append(tau); self.face.append(face); self.plen.append(plen); self.ntir.append(ntir)
        self.nb += 1

    def total(self):
        return torch.stack(self.tau, 0).sum(0)


def smooth_exits(dom, P, f, d_in, kmax=64, tau_min=0.0, cb=None):
    """Exact deterministic response of rays arriving at boundary point P (face f) along d_in (towards the surface).
    cb: streaming callback (see Exits); branches after every ray has terminated are not emitted."""
    n = P.shape[0]
    ex = Exits(cb); ex.kmax = kmax
    n0 = dom.normal(P, f)
    w_r, w_t, F0 = smooth_interact(d_in, n0, False, dom.ior)
    one3 = torch.ones((n, 3), dtype=DT, device=P.device)
    zero = torch.zeros(n, dtype=DT, device=P.device)
    ex.add(P, w_r, F0[:, None] * one3, f, zero, torch.zeros(n, dtype=torch.long, device=P.device))
    tau = (1.0 - F0)[:, None] * one3
    absorbed = torch.zeros_like(tau); lost = torch.zeros_like(tau)
    Pc, D = P, w_t
    plen = zero.clone(); ntir = torch.zeros(n, dtype=torch.long, device=P.device)
    act = tau.max(1).values > tau_min
    for k in range(kmax):
        t, f2 = dom.leave(Pc, D)
        ok = act & torch.isfinite(t)
        lost = lost + torch.where((act & ~ok)[:, None], tau, torch.zeros_like(tau))
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        absorbed = absorbed + torch.where(ok[:, None], tau * (1 - att), torch.zeros_like(tau))
        tau = torch.where(ok[:, None], tau * att, torch.zeros_like(tau))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, w_tr, F2 = smooth_interact(D, n2, True, dom.ior)
        plen = plen + t
        ex.add(P2, w_tr, torch.where(ok[:, None], tau * (1.0 - F2)[:, None], torch.zeros_like(tau)), f2, plen.clone(), ntir.clone())
        ntir = ntir + (ok & (F2 >= 1.0)).long()
        tau = torch.where(ok[:, None], tau * F2[:, None], torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau.max(1).values > tau_min)
        if cb is not None and not bool(act.any()):
            break
    ex.trapped = tau; ex.lost = lost; ex.absorbed = absorbed; ex.masked = torch.zeros_like(tau)
    return ex


def rough_exits(dom, P, f, d_in, gen, kmax=64, cb=None):
    """Splitting-estimator response of a rough (GGX) domain (one microfacet sample per interaction)."""
    n = P.shape[0]
    ex = Exits(cb); ex.kmax = kmax
    n0 = dom.normal(P, f)
    w_r, wt_r, w_t, wt_t = rough_interact(d_in, n0, False, dom.ior, dom.alpha, gen)
    one3 = torch.ones((n, 3), dtype=DT, device=P.device)
    zero = torch.zeros(n, dtype=DT, device=P.device)
    ex.add(P, w_r, wt_r[:, None] * one3, f, zero, torch.zeros(n, dtype=torch.long, device=P.device))
    tau = wt_t[:, None] * one3
    absorbed = torch.zeros_like(tau); lost = torch.zeros_like(tau)
    masked = (1.0 - wt_r - wt_t)[:, None] * one3                 # single-scattering GGX shadowing/masking loss (as Mitsuba)
    Pc, D = P, w_t
    plen = zero.clone(); ntir = torch.zeros(n, dtype=torch.long, device=P.device)
    act = tau.max(1).values > 0
    for k in range(kmax):
        t, f2 = dom.leave(Pc, D)
        ok = act & torch.isfinite(t)
        lost = lost + torch.where((act & ~ok)[:, None], tau, torch.zeros_like(tau))
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        absorbed = absorbed + torch.where(ok[:, None], tau * (1 - att), torch.zeros_like(tau))
        tau = torch.where(ok[:, None], tau * att, torch.zeros_like(tau))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, wt_rf, w_tr, wt_tr = rough_interact(D, n2, True, dom.ior, dom.alpha, gen)
        plen = plen + t
        ex.add(P2, w_tr, torch.where(ok[:, None], tau * wt_tr[:, None], torch.zeros_like(tau)), f2, plen.clone(), ntir.clone())
        masked = masked + torch.where(ok[:, None], tau * (1.0 - wt_rf - wt_tr)[:, None], torch.zeros_like(tau))
        tau = torch.where(ok[:, None], tau * wt_rf[:, None], torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau.max(1).values > 0)
        if cb is not None and not bool(act.any()):
            break
    ex.trapped = tau; ex.lost = lost; ex.absorbed = absorbed; ex.masked = masked
    return ex


def exits(dom, P, f, d_in, gen=None, kmax=64, cb=None):
    return rough_exits(dom, P, f, d_in, gen, kmax, cb) if dom.alpha > 0 else smooth_exits(dom, P, f, d_in, kmax, cb=cb)


def first_order_exits(dom, P, f, d_in):
    """C4 correspondence-only control: external reflection + the direct transmission chord T T (no internal reflection; light
    meeting TIR at the first internal hit is dropped). Smooth macro interfaces (no microfacet spread) on every fixture."""
    ex = smooth_exits(dom, P, f, d_in, kmax=1)
    return ex
