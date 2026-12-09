"""WL121 (relationship-centric transport, rapid feasibility): analytic float64 geometry and exact first-object transport (torch).

Scene (the WL119A / WL119B fixtures; constants imported from common_d01 / lens_b, never copied):
  room     open-front box x, z in [-1.5, 1.5], y in [0, 2]; faces 0 floor (y = 0), 1 back (z = -1.5), 2 left (x = -1.5),
           3 right (x = +1.5), 4 ceiling (y = 2); the front z = +1.5 is open (a ray leaving there is lost).
  objects  glass sphere S (radius 0.30, IOR 1.5), opaque Lambert sphere O (albedo 0.5), biconvex glass lens LZ (lens_b: two cap balls
           and the rim cylinder, IOR 1.5); exact quadratic intersections in float64 (the analytic surfaces; WL120's T-tests checked
           this kind of float64 trace against the Mitsuba engine on the sphere, WL119B's lens_analytic_b against the lens mesh).
  light    spherical Lambertian emitter of radius 0.15 and uniform radiance L (a gray scalar: every D01 light has equal RGB radiance).

Estimand family (first-object transport, 'dielectric-direct' / 'object-direct'): light -> object (every smooth-dielectric branch R,
T R^k T with exact unpolarised Fresnel factors, or one Lambert reflection) -> first room hit. A room point's irradiance from this
family is E_obj(x); its Lambert radiance is rho(x) / pi * E_obj(x). Exit rays that hit the light sphere are dropped (not a room hit).

Face coordinates (u, v) in metres from the face's corner: floor / ceiling (x + 1.5, z + 1.5), back (x + 1.5, y),
left / right (z + 1.5, y). The evaluation histogram uses bins of HB = 3.125 cm / 16 on every face, so every ECRO-style room level
(25, 12.5, 6.25, 3.125 cm) is an integer number of bins.
"""
import math, os, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_d01')); sys.path.insert(1, str(HERE.parent / 'ecro_d01b'))
import common_d01 as C  # noqa: E402  (numpy only)
import lens_b as LB  # noqa: E402  (numpy only)

DT = torch.float64
DEV = torch.device('cuda' if torch.cuda.is_available() and os.environ.get('WL121_CPU', '0') != '1' else 'cpu')
# bitwise reproducibility: CUDA atomic accumulation (index_add_) is order-dependent at 1e-16 and the EM fit amplifies it; the
# deterministic kernels cost ~ +26 % construction time (measured in development). Must precede the first cuBLAS call.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.use_deterministic_algorithms(True, warn_only=True)
EPS = 1e-9

HALF, ROOM_H = C.HALF, C.ROOM_H
FACE_NAMES = ('floor', 'back', 'left', 'right', 'ceiling')
FACE_SIZE = ((3.0, 3.0), (3.0, 2.0), (3.0, 2.0), (3.0, 2.0), (3.0, 3.0))       # (u extent, v extent) in metres
# Lambert albedo per face, gray = mean of the D01 RGB albedo (floor 0.5, back 0.6, left red, right green, ceiling 0.7)
FACE_RHO = tuple(float(np.mean(C.ALBEDO[m])) for m in (0, 1, 2, 3, 8))
HB = 0.03125 / 16                                                                # evaluation bin (m)
FACE_NB = tuple((int(round(su / HB)), int(round(sv / HB))) for su, sv in FACE_SIZE)
FACE_OFF = tuple(int(x) for x in np.cumsum([0] + [nu * nv for nu, nv in FACE_NB])[:-1])
NBINS = int(sum(nu * nv for nu, nv in FACE_NB))
LEVELS = {1: 0.25, 2: 0.125, 4: 0.0625, 8: 0.03125}                               # ECRO room level -> cell size (m)

R_SPH, R_LIGHT = C.R_SPH, C.R_LIGHT
IOR = 1.5
ALBEDO_OPAQUE = float(np.mean(C.ALBEDO[4]))


def t3(x):
    return torch.as_tensor(np.asarray(x, np.float64), dtype=DT, device=DEV)


def dot(a, b):
    return (a * b).sum(-1)


def normalize(v):
    return v / torch.linalg.norm(v, dim=-1, keepdim=True)


def onb(n):
    """Orthonormal tangents (t, b) of unit vectors n [k, 3] (Duff et al. 2017)."""
    sgn = torch.where(n[:, 2] >= 0, 1.0, -1.0).to(n.dtype)
    a = -1.0 / (sgn + n[:, 2]); b = n[:, 0] * n[:, 1] * a
    t = torch.stack([1.0 + sgn * n[:, 0] ** 2 * a, sgn * b, -sgn * n[:, 0]], -1)
    bb = torch.stack([b, sgn + n[:, 1] ** 2 * a, -n[:, 1]], -1)
    return t, bb


def _roots(a, b, c0):
    """Sorted real roots (lo, hi) of a t^2 + 2 b t + c0 = 0 (a >= 0); none -> (inf, -inf)."""
    disc = b * b - a * c0
    ok = disc >= 0
    q = -(b + torch.copysign(torch.sqrt(torch.clamp(disc, min=0.0)), b))
    t1 = q / torch.where(a > 0, a, torch.ones_like(a))
    t2 = torch.where(q != 0, c0 / torch.where(q != 0, q, torch.ones_like(q)), torch.zeros_like(q))
    lo, hi = torch.minimum(t1, t2), torch.maximum(t1, t2)
    inf = torch.full_like(lo, math.inf)
    return torch.where(ok, lo, inf), torch.where(ok, hi, -inf)


class Body:
    """Convex body = intersection of balls ('ball', centre, R) and +y-axis cylinders ('cyl', centre, R). Face index = constraint."""

    def __init__(self, cons, kind, ior=IOR):
        self.cons = [(k, t3(c), float(r)) for k, c, r in cons]
        self.kind = kind            # 'diel' or 'opaque'
        self.ior = float(ior)

    def bounds(self, o, d):
        lo, hi = [], []
        for k, c, r in self.cons:
            q = o - c
            if k == 'ball':
                l, h = _roots(torch.ones_like(q[:, 0]), dot(q, d), dot(q, q) - r * r)
            else:
                a = d[:, 0] ** 2 + d[:, 2] ** 2
                c0 = q[:, 0] ** 2 + q[:, 2] ** 2 - r * r
                l, h = _roots(a, d[:, 0] * q[:, 0] + d[:, 2] * q[:, 2], c0)
                vert = a == 0
                inside = c0 <= 0
                l = torch.where(vert, torch.where(inside, -math.inf, math.inf), l)
                h = torch.where(vert, torch.where(inside, math.inf, -math.inf), h)
            lo.append(l); hi.append(h)
        return torch.stack(lo, 1), torch.stack(hi, 1)

    def enter(self, o, d):
        lo, hi = self.bounds(o, d)
        t, f = lo.max(1)
        return torch.isfinite(t) & (t > EPS) & (t < hi.min(1).values), t, f

    def leave(self, o, d):
        _, hi = self.bounds(o, d)
        hi = torch.where(hi > 1e-7, hi, torch.full_like(hi, math.inf))
        t, f = hi.min(1)
        return t, f

    def normal(self, p, f):
        n = torch.zeros_like(p)
        for i, (k, c, r) in enumerate(self.cons):
            m = f == i
            if m.any():
                q = p[m] - c
                if k == 'cyl':
                    q = q.clone(); q[:, 1] = 0.0
                n[m] = q
        return normalize(n)


def sphere_body(c, kind):
    return Body([('ball', c, R_SPH)], kind)


def lens_body(c, kind='diel'):
    ct, cb = LB.cap_centres(np.asarray(c, np.float64))
    return Body([('ball', ct, LB.R_CURV), ('ball', cb, LB.R_CURV), ('cyl', c, LB.R_AP)], kind)


# ------------------------------------------------------------------------------------------------ smooth dielectric interface
def fresnel(cos_i, eta):
    """Unpolarised Fresnel reflectance (mean of s and p; Mitsuba's dielectric formula), eta = n_t / n_i. Returns (F, cos_t)."""
    cos_t = torch.sqrt(torch.clamp(1.0 - (1.0 - cos_i * cos_i) / (eta * eta), min=0.0))
    rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    F = 0.5 * (rs * rs + rp * rp)
    F = torch.where(cos_i <= 0, torch.ones_like(F), F)
    F = torch.where((1.0 - cos_i * cos_i) >= eta * eta, torch.ones_like(F), F)    # TIR
    return torch.clamp(F, 0.0, 1.0), cos_t


def interact(d, n_out, inside, ior):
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


KMAX = 8          # internal reflections followed by the deterministic split (branches R, T R^0 T ... T R^7 T)


def diel_split(body, P, f, d, kmax=KMAX):
    """Deterministic branch split of rays entering a smooth dielectric at P (face f) travelling along d. Returns a list of exit
    branches [(origin, direction, tau)], branch 0 = external reflection R, branch 1 + k = T R^k T, and the truncated / lost throughput."""
    n0 = body.normal(P, f)
    w_r, w_t, F0 = interact(d, n0, False, body.ior)
    out = [(P, w_r, F0)]
    tau = 1.0 - F0
    Pc, D = P, w_t
    resid = torch.zeros_like(tau); lost = torch.zeros_like(tau)
    act = tau > 1e-12
    for k in range(kmax):
        t, f2 = body.leave(Pc, D)
        ok = act & torch.isfinite(t)
        lost = lost + torch.where(act & ~ok, tau, torch.zeros_like(tau))
        t = torch.where(ok, t, torch.zeros_like(t))
        P2 = Pc + t[:, None] * D
        n2 = body.normal(P2, f2)
        w_rf, w_tr, F2 = interact(D, n2, True, body.ior)
        tau_ex = torch.where(ok, tau * (1.0 - F2), torch.zeros_like(tau))
        out.append((P2, w_tr, tau_ex))
        tau = torch.where(ok, tau * F2, torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau > 1e-12)
    resid = resid + tau
    return out, resid, lost


def cosine_dir(n, u1, u2):
    t, b = onb(n)
    r = torch.sqrt(u1); ph = 2 * math.pi * u2
    z = torch.sqrt(torch.clamp(1 - u1, min=0.0))
    return normalize(t * (r * torch.cos(ph))[:, None] + b * (r * torch.sin(ph))[:, None] + n * z[:, None])


# ------------------------------------------------------------------------------------------------ room
def room_hit(o, d, light_c=None):
    """First room face hit of rays starting inside the room. Returns (face [-1 lost / blocked], u, v, t)."""
    n = o.shape[0]
    big = torch.full((n,), math.inf, dtype=DT, device=o.device)
    cand = []
    # floor y=0, ceiling y=2, back z=-1.5, left x=-1.5, right x=+1.5, front z=+1.5 (open)
    def plane(axis, val):
        dd = d[:, axis]
        t = (val - o[:, axis]) / torch.where(dd != 0, dd, torch.ones_like(dd))
        return torch.where((dd != 0) & (t > 1e-9), t, big)
    T = torch.stack([plane(1, 0.0), plane(2, -HALF), plane(0, -HALF), plane(0, HALF), plane(1, ROOM_H), plane(2, HALF)], 1)
    t, fi = T.min(1)
    face = torch.where(fi == 5, torch.full_like(fi, -1), fi)
    face = torch.where(torch.isfinite(t), face, torch.full_like(fi, -1))
    if light_c is not None:
        q = o - light_c
        lo, hi = _roots(torch.ones_like(t), dot(q, d), dot(q, q) - R_LIGHT ** 2)
        blocked = torch.isfinite(lo) & (hi > 1e-9) & (torch.where(lo > 1e-9, lo, hi) < t)
        face = torch.where(blocked, torch.full_like(face, -1), face)
    p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
    u, v = face_uv(p, face)
    return face, u, v, t


def face_uv(p, face):
    x, y, z = p[:, 0] + HALF, p[:, 1], p[:, 2] + HALF
    u = torch.where((face == 0) | (face == 4) | (face == 1), x, z)
    v = torch.where((face == 0) | (face == 4), z, y)
    return u, v


def uv_to_world(face, u, v):
    """Inverse of face_uv (numpy or torch, scalar face)."""
    lib = torch if torch.is_tensor(u) else np
    if face == 0:
        return lib.stack([u - HALF, 0 * u, v - HALF], -1)
    if face == 4:
        return lib.stack([u - HALF, 0 * u + ROOM_H, v - HALF], -1)
    if face == 1:
        return lib.stack([u - HALF, v, 0 * u - HALF], -1)
    if face == 2:
        return lib.stack([0 * u - HALF, v, u - HALF], -1)
    return lib.stack([0 * u + HALF, v, u - HALF], -1)


def hist_index(face, u, v):
    """Flat evaluation-bin index (-1 outside)."""
    idx = torch.full_like(face, -1)
    for f in range(5):
        nu, nv = FACE_NB[f]
        m = face == f
        iu = torch.floor(u / HB).long(); iv = torch.floor(v / HB).long()
        ok = m & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        idx = torch.where(ok, FACE_OFF[f] + iv * nu + iu, idx)
    return idx


def deposit(hist, face, u, v, w):
    """Add flux w at (face, u, v) to the flat histogram (flux per bin; divide by HB^2 for irradiance)."""
    idx = hist_index(face, u, v)
    m = idx >= 0
    hist.index_add_(0, idx[m], w[m].to(hist.dtype))


def new_hist():
    return torch.zeros(NBINS, dtype=DT, device=DEV)


# ------------------------------------------------------------------------------------------------ light sampling
def cone_sample(p, lc, u1, u2):
    """Uniform direction in the cone that the light sphere (centre lc, radius R_LIGHT) subtends from points p. Returns (dir, Omega)."""
    w = lc - p
    dist = torch.linalg.norm(w, dim=-1)
    w = w / dist[:, None]
    sin_m = torch.clamp(R_LIGHT / dist, max=1.0)
    cos_m = torch.sqrt(1 - sin_m ** 2)
    ct = 1 - u1 * (1 - cos_m)
    st = torch.sqrt(torch.clamp(1 - ct * ct, min=0.0))
    ph = 2 * math.pi * u2
    t, b = onb(w)
    d = normalize(t * (st * torch.cos(ph))[:, None] + b * (st * torch.sin(ph))[:, None] + w * ct[:, None])
    return d, 2 * math.pi * (1 - cos_m)


# ------------------------------------------------------------------------------------------------ first-object transport
def object_exits(body, P, f, d_in, gen=None):
    """Exit rays of light arriving at the object surface point P (face f) along d_in (travelling towards the surface).
    Returns a list of (branch, origin, direction, tau): dielectric -> deterministic split; opaque -> one cosine-sampled Lambert ray
    (needs gen)."""
    if body.kind == 'diel':
        br, resid, lost = diel_split(body, P, f, d_in)
        return [(b, o, w, t) for b, (o, w, t) in enumerate(br)]
    n = body.normal(P, f)
    u = torch.rand((P.shape[0], 2), generator=gen, dtype=DT, device=P.device)
    w = cosine_dir(n, u[:, 0], u[:, 1])
    return [(0, P, w, torch.full_like(u[:, 0], ALBEDO_OPAQUE))]


def push_rays(body, P, f, d_in, phi, hist, light_c, gen=None):
    """Exact first-object transport of rays (P, f, d_in) with flux phi into the histogram. Returns the deposited flux."""
    tot = 0.0
    for b, o, w, tau in object_exits(body, P, f, d_in, gen):
        face, u, v, _ = room_hit(o, w, light_c)
        wt = phi * tau
        deposit(hist, face, u, v, torch.where(face >= 0, wt, torch.zeros_like(wt)))
        tot += float(torch.where(face >= 0, wt, torch.zeros_like(wt)).sum())
    return tot


# ------------------------------------------------------------------------------------------------ cameras
def camera_rays(cam, res):
    """Pinhole rays of a D01 / D01B camera dict (o, t, fov in degrees along x; up +y). Pixel (row j, column i), row 0 at the top."""
    o = np.asarray(cam['o'], np.float64); tg = np.asarray(cam['t'], np.float64)
    fw = tg - o; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 1.0, 0]); rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    th = math.tan(math.radians(cam['fov']) / 2)
    i = (np.arange(res) + 0.5) / res * 2 - 1
    X, Y = np.meshgrid(i * th, -i * th)
    D = fw[None, None] + X[..., None] * rt[None, None] + Y[..., None] * up[None, None]
    D /= np.linalg.norm(D, axis=-1, keepdims=True)
    return t3(np.broadcast_to(o, D.shape).reshape(-1, 3).copy()), t3(D.reshape(-1, 3))
